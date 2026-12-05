"""Counterfactual answer probes for four-choice crop rollouts."""

import hashlib
import json
import math
import random
import re


OPTIONS = "ABCD"
ANSWER_REQUEST = (
    "Answer the original question now with a single option letter (A, B, C, or D)."
    "<|im_end|>\n<|im_start|>assistant\n<answer>\n"
)
OPTION_LINE = re.compile(r"(?:^|(?<=[?:？：]))[ \t]*\(?([A-D])[.)、:：][ \t]*\S", re.MULTILINE)


def correct_option(raw_prompt, ground_truth):
    """Recognize explicit four-choice prompts and their answer letters."""
    user_text = raw_prompt
    if not isinstance(raw_prompt, str):
        user_text = next((turn["content"] for turn in reversed(raw_prompt) if turn["role"] == "user"), "")
    if isinstance(ground_truth, str) and isinstance(user_text, str):
        letter = ground_truth.strip().upper()
        if len(letter) == 1 and letter in OPTIONS and set(OPTION_LINE.findall(user_text)) == set(OPTIONS):
            return OPTIONS.index(letter)
    return None


def random_crop_boxes(image_size, real_box, count, seed):
    """Draw uniformly from same-size crops of the original, excluding the real box."""
    x0, y0, x1, y1 = real_box
    width, height = x1 - x0, y1 - y0
    columns, rows = image_size[0] - width + 1, image_size[1] - height + 1
    alternatives = columns * rows - 1
    if alternatives <= 0:
        return []

    rng = random.Random(seed)
    real_position = y0 * columns + x0
    boxes = []
    for _ in range(count):
        position = rng.randrange(alternatives)
        if position >= real_position:
            position += 1
        y, x = divmod(position, columns)
        boxes.append([x, y, x + width, y + height])
    return boxes


def rollout_request_seed(seed, step, data_source, trajectory_id, turn):
    identity = json.dumps([seed, step, data_source, trajectory_id, turn], separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'big') & (2**63 - 1)


class CropCreditScorer:
    def __init__(self, tokenizer, engine, sampling_params, batch_size):
        self.engine = engine
        self.batch_size = batch_size
        prefix = tokenizer.encode(ANSWER_REQUEST, add_special_tokens=False)
        self.option_ids = []
        for option in OPTIONS:
            ids = tokenizer.encode(ANSWER_REQUEST + option, add_special_tokens=False)
            if ids[:-1] != prefix:
                raise ValueError("Each answer letter must be one token after the crop probe prefix")
            self.option_ids.append(ids[-1])
        if len(set(self.option_ids)) != len(OPTIONS):
            raise ValueError("The crop probe option letters must have distinct token IDs")
        self.option_params = [sampling_params.clone() for _ in self.option_ids]
        for params, option_id in zip(self.option_params, self.option_ids):
            params.allowed_token_ids = [option_id]

    def score(self, branches, gold_index):
        """Read raw next-token log probabilities from vLLM V1's output sampler."""
        # V1 returns probabilities from before the allowed-token mask. Force
        # each option to be returned without computing logits for prompt tokens.
        requests = [branch for branch in branches for _ in self.option_ids]
        values = []
        for start in range(0, len(requests), self.batch_size):
            batch = requests[start:start + self.batch_size]
            options = [self.option_params[(start + offset) % len(self.option_ids)] for offset in range(len(batch))]
            outputs = self.engine.generate(prompts=batch, sampling_params=options, use_tqdm=False)
            if len(outputs) != len(batch):
                raise RuntimeError("The crop probe engine returned a different number of outputs than requests")
            for params, output in zip(options, outputs):
                completion, = output.outputs
                token_id, = params.allowed_token_ids
                if list(completion.token_ids) != [token_id] or not completion.logprobs:
                    return None
                score = completion.logprobs[0].get(token_id)
                if score is None or not math.isfinite(score.logprob):
                    return None
                values.append(score.logprob)

        probabilities = []
        for start in range(0, len(values), len(OPTIONS)):
            option_values = values[start:start + len(OPTIONS)]
            maximum = max(option_values)
            weights = [math.exp(value - maximum) for value in option_values]
            probabilities.append(weights[gold_index] / sum(weights))
        return probabilities
