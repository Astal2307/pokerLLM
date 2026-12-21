from .llm_agent import LLMAgent
import torch


class RLAgent(LLMAgent):
    def __init__(self, num_actions, name, model, tokenizer, config):
        super().__init__(num_actions, name, model, tokenizer, config)

        self.all_actions = ["call", "raise", "fold", "check"]
        self.valid_action_tokens = [tokenizer.encode(
            action,
            add_special_tokens=False,
        )[0] for action in self.all_actions]

        self.tokenizer.padding_side = "right"

    def get_distribution_from_prompt(self, prompt, legal_actions):
        messages = [{"role": "user", "content": prompt}]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        #with torch.no_grad():
        outputs = self.model(**model_inputs)
        
        illegal_actions = [i for i in range(self.num_actions) if i not in legal_actions]
        # all_actions = ["Call", "Raise", "Fold", "Check"]
        
        logits = outputs.logits[0, -1, :]
        action_logits = logits[self.valid_action_tokens]
        action_logits[illegal_actions] = -torch.inf
        
        dist = torch.distributions.Categorical(logits=action_logits.float())
        
        return dist

    def get_distribution(self, state):
        prompt = self.build_prompt(state)

        dist = self.get_distribution_from_prompt(prompt, list(state["legal_actions"].keys()))

        return dist

    def get_distribution_batch(self, states):
        prompts = [self.build_prompt(state) for state in states]
        legal_actions = [list(state["legal_actions"].keys()) for state in states]

        dist = self.get_distribution_from_prompt_batch(prompts, legal_actions)

        return dist

    def get_distribution_from_prompt_batch(self, prompts, legal_actions):
        messages = [[{"role": "user", "content": prompt}] for prompt in prompts]

        texts = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        model_inputs = self.tokenizer(texts, padding=True, return_tensors="pt").to(self.model.device)
        
        outputs = self.model(**model_inputs)

        illegal_mask = torch.tensor([[j not in legal_actions[i] for j in range(len(self.all_actions))] for i in range(len(legal_actions))]).to(self.model.device)

        last_idx = model_inputs.attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(len(prompts), device=self.model.device)

        logits = outputs.logits[batch_idx, last_idx, :]

        action_logits = logits[:, self.valid_action_tokens]

        action_logits = torch.masked_fill(action_logits, illegal_mask, -torch.inf)

        dist = torch.distributions.Categorical(logits=action_logits.float())

        return dist

    def step(self, state):
        action, _ = self.eval_step(state)

        return action

    def eval_step(self, state):
        dist = self.get_distribution(state)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        info = {
            "prompt": self.build_prompt(state),
            "legal_actions": list(state["legal_actions"]),
            "action": action.item(),
            "log_prob": log_prob.item(),
            "entropy": entropy.item()
        }

        self.infos.append(info)

        return action.item(), info