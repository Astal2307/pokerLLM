class Agent:
    def __init__(self, num_actions):
        self.num_actions = num_actions

    def step(self, state):
        raise NotImplementedError

    def eval_step(self, state):
        raise NotImplementedError