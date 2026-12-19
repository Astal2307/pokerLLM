from .runner import Runner
import torch


class Trainer:
    def __init__(self, agent, opponent, config):
        self.agent = agent
        self.opponent = opponent
        self.config = config

        self.runner = Runner([self.agent, self.opponent])
        self.player_id = self.agent.player_id

        self.trainable_params = [
            p for p in self.agent.model.parameters()
            if p.requires_grad
        ]
        self.optimizer = torch.optim.AdamW(
            params=self.trainable_params,
            lr=config.learning_rate,
            weight_decay=0.0
        )

    def collect_trajectories(self, num_hands):
        self.agent.model.eval()

        with torch.no_grad():
            _, history = self.runner.run(num_hands)

        trajectories = []
        for hand in history:
            if not hand["infos"][self.player_id]:
                continue

            hand_traj = {}

            hand_traj["reward"] = hand["payoffs"][self.player_id]
            hand_traj["steps"] = hand["infos"][self.player_id]

            trajectories.append(hand_traj)

        return trajectories


    def compute_advantages(self, trajectories):
        rewards = torch.tensor([traj["reward"] for traj in trajectories], device=self.agent.model.device, dtype=torch.float32)
        if len(rewards) <= 1:
            advantages = rewards
        else:
            advantages = rewards + (rewards - rewards.sum())/(len(rewards) - 1)

        return advantages


    def train_step(self, trajectories):
        if not trajectories:
            return
        self.agent.model.train()
        self.optimizer.zero_grad()

        advantages = self.compute_advantages(trajectories)

        mean_reward = 0.0 ##
        action_to_look = trajectories[0]["steps"][0]["action"]
        prob_action_to_look = None
        step_to_look = None

        for hand_idx in range(len(trajectories)):
            hand = trajectories[hand_idx]
            for step in hand["steps"]:
                dist = self.agent.get_distribution_from_prompt(step["prompt"], step["legal_actions"])
                
                action = torch.tensor(
                    step["action"],
                    dtype=torch.long,
                    device=dist.logits.device
                )

                log_prob = dist.log_prob(action)
                entropy = dist.entropy()

                loss = (-advantages[hand_idx] * log_prob - self.config.entropy_coeff * entropy) / len(trajectories)
                loss.backward()

                mean_reward += hand["reward"] / len(trajectories) ##
                if not prob_action_to_look:
                    prob_action_to_look = torch.exp(log_prob).item()
                    step_to_look = step

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.trainable_params,
            max_norm=self.config.max_grad_norm
        )
        print(f"Grad norm: {grad_norm}")
        print(f"Mean reward: {mean_reward}")
        print(f"Advantages: {advantages.tolist()}")
        print(f"Prob of action {action_to_look} before train_step: {prob_action_to_look}")

        self.optimizer.step()

        return step_to_look

    def train(self, num_iterations):
        pass