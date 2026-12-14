class Agent:
    def __init__(self, num_actions):
        self.num_actions = num_actions
        self.infos = []

    def step(self, state):
        raise NotImplementedError

    def eval_step(self, state):
        raise NotImplementedError