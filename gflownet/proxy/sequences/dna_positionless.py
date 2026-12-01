"""
Reward for the Toy DNA Sequence scorer environment.

This one will be different by scoring substrings higher.
This means that we will have a reward function which
scores the sequence according to which one has the best
common substring. The longer the common substring,
the higher the score.

So for example, if we have "ACGT" as our reference and we have:
1. ACGGGG, then the best common substring is ACG.
2. AGGGGG, then the best common substring is A.
3. TTTTTT, then the best common substring is "".
Note that all generated strings will have the same length.

We will score the following:
e^(beta * length_of_best_common_substring) + epsilon

We can do this by calculating the longest common substring.
"""

import torch
from torchtyping import TensorType

from gflownet.proxy.base import Proxy
from gflownet.utils.common import tfloat


class DNAPositionlessScorer(Proxy):
    def __init__(
        self,
        substring="ACGT",
        beta=2.0,
        use_exp=True,
        **kwargs,
    ):
        """
        Parameters
        ----------
        substring : str
            The substring to compare against.
        """
        super().__init__(**kwargs)
        self.substring = substring
        self.beta = beta
        self.use_exp = use_exp

    def longest_common_substring(self, s1: str, s2: str) -> int:
        """
        Finds the length of the longest common substring between two strings.
        """
        import numpy as np
        L = np.zeros((len(s1) + 1, len(s2) + 1), dtype=int)
        longest = 0.0
        
        # traceback = np.zeros((len(s1) + 1, len(s2) + 1, 2), dtype=int)
        # essentially an adaptation of needleman wunsch
        for i in range(1, len(s1) + 1):
            for j in range(1, len(s2) + 1):
                if s1[i - 1] == s2[j - 1]:
                    L[i][j] = L[i - 1][j - 1] + 1
                    if L[i][j] > longest:
                        longest = L[i][j]
                        # traceback[i][j] = (i - 1, j - 1)
                else:
                    L[i][j] = 0
        
        # now let's print the traceback to see the longest common substring
        """
        i, j = np.unravel_index(np.argmax(L), L.shape)
        longest_substring = ""
        while L[i][j] != 0:
            longest_substring = s1[i - 1] + longest_substring
            i, j = traceback[i][j]
        print(f"Longest common substring between {s1} and {s2} is: {longest_substring}")
        raise ValueError(f'Debugging point...')
        """
        return torch.tensor(longest, dtype=self.float)

    def __call__(self, states: TensorType["batch", 1]) -> TensorType["batch"]:
        states = torch.as_tensor(states, dtype=self.float)
        states = states.reshape(states.shape[0], -1, 5)
        states = states[:, :, 1:].permute(0, 2, 1)

        from tangermeme.utils import characters # convert the one hot encoding
        states_as_char = [
            characters(states[i])
            for i in range(states.shape[0])
        ]

        rewards = torch.zeros(states.shape[0], dtype=self.float)
        for i, state_string in enumerate(states_as_char):
            # now let's find the longest common substring between the two
            if self.use_exp:
                rewards[i] = torch.exp(self.beta * self.longest_common_substring(self.substring, state_string)) + 1e-8
            else:
                # give a sparse reward based on whether the state string has the substring
                is_substring_in_string = self.substring in state_string
                rewards[i] = self.beta * int(is_substring_in_string) + 1e-8

        return rewards.to(self.device)
