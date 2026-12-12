import torch
from gflownet.proxy.base import Proxy

class SequenceScrabble_score(Proxy):
    def __init__(self, values=None, patterns=None, pattern_values=None, default_value =0.01, **kwargs):
        super().__init__(**kwargs)
        self.values = dict(values or {})
        self.default_value = default_value
        self.patterns = patterns
        self.pattern_values = pattern_values

    def __call__(self, states):
        if self.patterns is None:
            scores = [
                self.values.get(state, self.default_value)
                for state in states
            ]
        else:
            scores = []
            for state in states:
                values = [self.pattern_values[i]
                          for i in range(len(self.patterns))
                          if self.patterns[i] in state
                          ]
                scores.append(sum(values) if values else self.default_value)
        return torch.tensor(scores, device=self.device, dtype=self.float)
