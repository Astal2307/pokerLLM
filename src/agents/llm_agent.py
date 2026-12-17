from .base import Agent
import numpy as np
import torch
from collections import Counter


class LLMAgent(Agent):
    def __init__(self, num_actions, name, model, tokenizer, config):
        super().__init__(num_actions)

        self.name = name
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.use_raw = False
        self.player_id = None

        self.total_requests = 0
        self.invalid_responses = 0
        self.fallback_count = 0

        self.infos = []

    def build_prompt(self, state):
        template = self.config.make_prompt()
        streets = {
            0: "Pre-flop",
            3: "Flop",
            4: "Turn",
            5: "River"
        }
        return template.format(
            hand=", ".join(state["raw_obs"]["hand"]),
            public_cards=", ".join(state["raw_obs"]["public_cards"]),
            pot=sum(state["raw_obs"]["all_chips"]),
            contribution=state["raw_obs"]["my_chips"],
            all_contribution=", ".join(str(chips) for chips in state["raw_obs"]["all_chips"]),
            action_history=state["action_record"],
            player_id=self.player_id,
            legal_actions=", ".join(state["raw_legal_actions"]),
            street=streets.get(len(state["raw_obs"]["public_cards"]), "Unknown"),
            amount_to_call=max(state["raw_obs"]["all_chips"]) - state["raw_obs"]["my_chips"]
        )

    def generate(self, prompt, state):
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=16
        )

        with torch.no_grad():
            outputs = self.model(**model_inputs)

        illegal_actions = [i for i in range(4) if i not in list(state["legal_actions"].keys())]
        all_actions = ["Call", "Raise", "Fold", "Check"]

        logits = outputs.logits[0, -1, :]
        action_logits = logits[[6659, 18704, 19961, 2028]]
        action_logits[illegal_actions] = -torch.inf
        probs = torch.softmax(action_logits.float(), dim=-1)

        dist = torch.distributions.Categorical(logits=action_logits.float())

        actions_10k = dist.sample((10000,)).tolist()
        c = Counter(actions_10k)

        for i in range(len(all_actions)):
            print(f"{all_actions[i]}: prob {probs[i]}; empirical {c[i] / 10000}; diff {probs[i] - c[i] / 10000}")

        print("\n")

        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        try:
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

        return thinking_content, content

    def parse_action(self, response, state):
        response = response.strip().lower()

        if response not in state["raw_legal_actions"]:
            return None

        actions = ["call", "raise", "fold", "check"]
        return actions.index(response)

    def step(self, state):
        action, _ = self.eval_step(state)
        
        return action

    def eval_step(self, state):
        self.total_requests += 1

        prompt = self.build_prompt(state)
        thinking_content, content = self.generate(prompt, state)
        action = self.parse_action(content, state)

        fallback_used = False
        
        if action is None:
            self.total_requests += 1
            self.invalid_responses += 1

            thinking_content, content = self.generate(prompt + "\nPlease choose a legal action from the list above.", state)
            action = self.parse_action(content, state)
        
        if action is None:
            self.fallback_count += 1
            self.invalid_responses += 1

            fallback_used = True
            action = np.random.choice(list(state["legal_actions"].keys()))

        info = {
            "thinking_content": thinking_content,
            "response_content": content,
            "fallback_used": fallback_used,
            "probs": {}
        }

        self.infos.append(info)

        return action, info