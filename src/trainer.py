from .runner import Runner
import torch
from torch.distributions import Categorical, kl_divergence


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

        mean_reward = sum(
            hand["reward"] for hand in trajectories
        ) / len(trajectories)
        action_to_look = trajectories[0]["steps"][0]["action"]
        prob_action_to_look = None

        total_loss = 0.0
        total_entropy = 0.0
        total_steps = sum(len(traj["steps"]) for traj in trajectories)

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

                total_loss += loss.item()
                total_entropy += entropy.item()

                if not prob_action_to_look:
                    prob_action_to_look = torch.exp(log_prob).item()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.trainable_params,
            max_norm=self.config.max_grad_norm
        )
        #print(f"Grad norm: {grad_norm}")
        #print(f"Mean reward: {mean_reward}")
        #print(f"Advantages: {advantages.tolist()}")
        #print(f"Prob of action {action_to_look} before train_step: {prob_action_to_look}")

        self.optimizer.step()

        mean_entropy = total_entropy / total_steps

        return total_loss, mean_reward, grad_norm, mean_entropy

    @torch.no_grad()
    def evaluate_policy(self, test_states):
        self.agent.model.eval()
        probs = []
        for state in test_states:
            for step in state["steps"]:
                prompt, legal_actions = step["prompt"], step["legal_actions"]
                dist = self.agent.get_distribution_from_prompt(prompt, legal_actions)
                probs.append(dist.probs)

        return torch.stack(probs)

    def compute_kl(self, ref_probs, old_probs, new_probs):
        ref_dist = Categorical(probs=ref_probs)
        old_dist = Categorical(probs=old_probs)
        new_dist = Categorical(probs=new_probs)

        ref_kl = kl_divergence(new_dist, ref_dist)
        step_kl = kl_divergence(new_dist, old_dist)

        return ref_kl, step_kl

    def train(self, num_iterations):
        test_states = self.collect_trajectories(32)
        ref_probs = self.evaluate_policy(test_states)
        old_probs = ref_probs.clone()

        for epoch in range(1, num_iterations + 1):
            torch.cuda.reset_peak_memory_stats()

            train_states = self.collect_trajectories(self.config.hands_per_iteration)
            if not train_states:
                continue
            loss, mean_reward, grad_norm, mean_entropy = self.train_step(train_states)
            new_probs = self.evaluate_policy(test_states)

            old_probs_mean = old_probs.mean(dim=0)

            ref_kl, step_kl = self.compute_kl(ref_probs, old_probs, new_probs)
            old_probs = new_probs.clone()

            new_probs_mean = new_probs.mean(dim=0)
            all_actions = ["Call", "Raise", "Fold", "Check"]

            print(f"EPOCH {epoch}: Mean reward {mean_reward}; Loss {loss}")
            print(f"Grad norm {grad_norm}; Mean entropy {mean_entropy}")
            print(f"Ref KL: mean {ref_kl.mean()}; max {ref_kl.max()}")
            print(f"Step KL: mean {step_kl.mean()}; max {step_kl.max()}")
            print("Probs change:")
            for i in range(4):
                print(f"{all_actions[i]}: {old_probs_mean[i]} -> {new_probs_mean[i]} (diff {new_probs_mean[i] - old_probs_mean[i]})")
            print(f"VRAM allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GiB")
            print(f"VRAM peak: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
            print(f"VRAM peak reserved: {torch.cuda.max_memory_reserved() / 1024**3:.2f} GiB")
            print("\n")