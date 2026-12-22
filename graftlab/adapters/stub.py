"""A model whose scores are its weights, so an edit's true effect is known before anything is scored.

The tensor skill.<behavior> holds the accuracy on that behavior. An item's prompt is "<behavior> <difficulty>", with
difficulty between 0 and 1, and the model is right when difficulty is below its skill. skill.loop is the share of empty
answers and skill.drift moves the next-token distribution.
"""

from ..scoring import log_softmax


class Adapter:
    def __init__(self, weights, folder=None, settings=None):
        self.skill = {name.removeprefix("skill."): t.values()[0] for name, t in weights.items()}

    def answers(self, prompts):
        out = []
        for prompt in prompts:
            behavior, difficulty = prompt.split()
            hard = float(difficulty)
            out.append("" if hard > 1 - self.skill["loop"] else "yes" if hard < self.skill[behavior] else "no")
        return out

    def logprobs(self, prompts):
        return [log_softmax([self.skill["drift"], 0.0]) for _ in prompts]

    def state_means(self, layers, prompts):
        raise NotImplementedError("the stub has no layers")

    def removing(self, removals):
        raise NotImplementedError("the stub has no layers")

    def close(self):
        pass

    def unit_effects(self, rule, items, weights):
        raise NotImplementedError("the stub has no units")

    def unit_sums(self, rule, prompts, groups):
        raise NotImplementedError("the stub has no units")
