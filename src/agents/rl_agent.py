from .llm_agent import LLMAgent
import torch


class RLAgent(LLMAgent):
    def __init__(self, num_actions, name, model, tokenizer, config):
        super().__init__(num_actions, name, model, tokenizer, config)

        all_actions = ["call", "raise", "fold", "check"]
        self.vaild_action_tokens = [tokenizer.encode(
            action,
            add_special_tokens=False,
        ).squeeze(0) for action in all_actions]

    def get_distribution(self, state):
        prompt = self.build_prompt(state)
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

        illegal_actions = [i for i in range(len(self.num_actions)) if i not in list(state["legal_actions"].keys())]
        # all_actions = ["Call", "Raise", "Fold", "Check"]

        logits = outputs.logits[0, -1, :]
        action_logits = logits[self.vaild_action_tokens]
        action_logits[illegal_actions] = -torch.inf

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
            "log_prob": log_prob,
            "entropy": entropy
        }

        self.infos.append(info)

        return action.item(), info