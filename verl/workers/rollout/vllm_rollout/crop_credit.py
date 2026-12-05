"""Counterfactual answer probes for four-choice crop rollouts."""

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


class CropCreditScorer:
    def __init__(self, tokenizer, engine, sampling_params, batch_size):
        self.engine = engine
        self.sampling_params = sampling_params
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

    def score(self, branches, gold_index):
        """Read the teacher-forced log probability of every option at the same prefix."""
        requests = [dict(branch, prompt_token_ids=branch['prompt_token_ids'] + [token_id])
                    for branch in branches for token_id in self.option_ids]
        values = []
        for start in range(0, len(requests), self.batch_size):
            batch = requests[start:start + self.batch_size]
            outputs = self.engine.generate(prompts=batch, sampling_params=self.sampling_params, use_tqdm=False)
            if len(outputs) != len(batch):
                raise RuntimeError("The crop probe engine returned a different number of outputs than requests")
            for request, output in zip(batch, outputs):
                logprobs = output.prompt_logprobs
                token_id = request['prompt_token_ids'][-1]
                last_token = logprobs[-1] if logprobs else None
                if not last_token or token_id not in last_token or not math.isfinite(last_token[token_id].logprob):
                    return None
                values.append(last_token[token_id].logprob)

        probabilities = []
        for start in range(0, len(values), len(OPTIONS)):
            option_values = values[start:start + len(OPTIONS)]
            maximum = max(option_values)
            weights = [math.exp(value - maximum) for value in option_values]
            probabilities.append(weights[gold_index] / sum(weights))
        return probabilities
