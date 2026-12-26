class Config:
    def __init__(self):
        self.model_name = "Qwen/Qwen3-4B"

        self.learning_rate = 1e-6
        self.hands_per_iteration = 32
        self.entropy_coeff = 0.01
        self.max_grad_norm = 1.0
        self.num_iterations = 100
        self.batch_size = 32

        self.save_every = 50
        self.checkpoint_dir = "/content/drive/MyDrive/pokerLLM/checkpoints"
        self.run_name = None

        self.eval_every = 50
        self.eval_hands = 200
        self.eval_seed = 1337

        self.policy_eval_every = 10
        self.eval_hands_per_situation = 25

    def make_prompt(self):
        prompt_template = """
        You are playing a fixed-limit Texas Hold'em.

        Your hand: {hand}
        Public cards: {public_cards}
        Pot: {pot}
        Your contribution: {contribution}
        All contribution: {all_contribution}
        Street: {street}
        Amount to call: {amount_to_call}

        Action history (your id is {player_id}):
        {action_history}

        Legal actions: {legal_actions}

        Choose exactly one legal action.
        Do not provide any explanation.
        """

        return prompt_template