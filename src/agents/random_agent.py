from .base import Agent
import numpy as np
from collections import OrderedDict


class RandomAgent(Agent):
    def __init__(self, num_actions, name):
        super().__init__(num_actions)

        self.use_raw = False
        self.name = name

        self.infos = []

    def step(self, state):
        step = np.random.choice(list(state["legal_actions"].keys()))
        return step

    def eval_step(self, state):
        probs = [0 for _ in range(self.num_actions)]

        for i in state["legal_actions"]:
            probs[i] = 1 / len(state["legal_actions"])

        info = {}
        info["probs"] = {state["raw_legal_actions"][i]: probs[list(state["legal_actions"].keys())[i]] for i in range(len(state["raw_legal_actions"]))}

        self.infos.append(info)

        return self.step(state), info