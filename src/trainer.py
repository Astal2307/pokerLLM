from .runner import Runner
import torch
from torch.distributions import Categorical, kl_divergence
from math import ceil
import time
import trackio
from pathlib import Path
import numpy as np
import rlcard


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

        self.batch_size = self.config.batch_size

        self.start_epoch = 0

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

    def build_policy_test_states(self):
        env = rlcard.make(
            "limit-holdem",
            config={"seed": 2027}
        )

        preflop_sb_states = []
        while len(preflop_sb_states) < self.config.eval_hands_per_situation:
            state, player_id = env.reset()
        
            if player_id == self.player_id:
                preflop_sb_states.append({
                    "scenario": "preflop_sb",
                    "steps": [{
                        "prompt": self.agent.build_prompt(state),
                        "legal_actions": list(state["legal_actions"])
                    }]
                })

        preflop_call_states = []
        while len(preflop_call_states) < self.config.eval_hands_per_situation:
            state, player_id = env.reset()
            
            if player_id != self.player_id:            
                state, player_id = env.step("call", raw_action=True)
                preflop_call_states.append({
                    "scenario": "preflop_call",
                    "steps": [{
                        "prompt": self.agent.build_prompt(state),
                        "legal_actions": list(state["legal_actions"])
                    }]
                })

        preflop_raise_states = []
        while len(preflop_raise_states) < self.config.eval_hands_per_situation:
            state, player_id = env.reset()
        
            if player_id != self.player_id:    
                state, player_id = env.step("raise", raw_action=True)
                preflop_raise_states.append({
                    "scenario": "preflop_raise",
                    "steps": [{
                        "prompt": self.agent.build_prompt(state),
                        "legal_actions": list(state["legal_actions"])
                    }]
                })

        flop_states = []
        while len(flop_states) < self.config.eval_hands_per_situation:
            state, player_id = env.reset()
        
            if player_id != self.player_id:            
                state, player_id = env.step("call", raw_action=True)
                state, player_id = env.step("check", raw_action=True)

                action = "check" if len(flop_states) < (self.config.eval_hands_per_situation + 1) // 2 else "raise"
                state, player_id = env.step(action, raw_action=True)

                flop_states.append({
                    "scenario": "flop",
                    "steps": [{
                        "prompt": self.agent.build_prompt(state),
                        "legal_actions": list(state["legal_actions"])
                    }]
                })

        turn_states = []
        while len(turn_states) < self.config.eval_hands_per_situation:
            state, player_id = env.reset()

            if player_id != self.player_id:            
                state, player_id = env.step("call", raw_action=True)
                state, player_id = env.step("check", raw_action=True)
                
                state, player_id = env.step("check", raw_action=True)
                state, player_id = env.step("check", raw_action=True)

                action = "check" if len(turn_states) < (self.config.eval_hands_per_situation + 1) // 2 else "raise"
                state, player_id = env.step(action, raw_action=True)

                turn_states.append({
                    "scenario": "turn",
                    "steps": [{
                        "prompt": self.agent.build_prompt(state),
                        "legal_actions": list(state["legal_actions"])
                    }]
                })

        river_states = []
        while len(river_states) < self.config.eval_hands_per_situation:
            state, player_id = env.reset()

            if player_id != self.player_id:            
                state, player_id = env.step("call", raw_action=True)
                state, player_id = env.step("check", raw_action=True)
                
                state, player_id = env.step("check", raw_action=True)
                state, player_id = env.step("check", raw_action=True)

                state, player_id = env.step("check", raw_action=True)
                state, player_id = env.step("check", raw_action=True)

                action = "check" if len(river_states) < (self.config.eval_hands_per_situation + 1) // 2 else "raise"
                state, player_id = env.step(action, raw_action=True)

                river_states.append({
                    "scenario": "river",
                    "steps": [{
                        "prompt": self.agent.build_prompt(state),
                        "legal_actions": list(state["legal_actions"])
                    }]
                })

        return preflop_sb_states + preflop_call_states + preflop_raise_states + flop_states + turn_states + river_states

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

        total_loss = 0.0
        total_entropy = 0.0
        total_steps = sum(len(traj["steps"]) for traj in trajectories)

        steps = []
        steps_idx = []
        for traj_idx in range(len(trajectories)):
            traj = trajectories[traj_idx]
            for step in traj["steps"]:
                steps.append(step)
                steps_idx.append(traj_idx)

        for i in range(0, total_steps, self.batch_size):
            step_batch = steps[i:i + self.batch_size]
            batch_idx = steps_idx[i:i + self.batch_size]
            batch_advantages = advantages[batch_idx]
            
            prompts = [step["prompt"] for step in step_batch]
            legal_actions = [step["legal_actions"] for step in step_batch]
            actions = torch.tensor([step["action"] for step in step_batch], dtype=torch.long, device=self.agent.model.device)

            dist = self.agent.get_distribution_from_prompt_batch(prompts, legal_actions)

            log_probs = dist.log_prob(actions)
            entropy = dist.entropy()

            losses = (
                -batch_advantages * log_probs
                - self.config.entropy_coeff * entropy
            )

            loss = losses.sum() / len(trajectories)
            loss.backward()

            total_loss += loss.item()
            total_entropy += entropy.sum().item()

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

        return total_loss, mean_reward, grad_norm, mean_entropy, total_steps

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

    @torch.no_grad()
    def evaluate_policy_batch(self, trajectories):
        self.agent.model.eval()

        steps = []
        for traj_idx in range(len(trajectories)):
            traj = trajectories[traj_idx]
            for step in traj["steps"]:
                steps.append(step)

        probs = []

        for i in range(0, len(steps), self.batch_size):
            step_batch = steps[i:i + self.batch_size]
            prompts = [step["prompt"] for step in step_batch]
            legal_actions = [step["legal_actions"] for step in step_batch]

            dist = self.agent.get_distribution_from_prompt_batch(prompts, legal_actions)
            probs.append(dist.probs)

        return torch.cat(probs, dim=0)


    def compute_kl(self, ref_probs, old_probs, new_probs):
        ref_dist = Categorical(probs=ref_probs)
        old_dist = Categorical(probs=old_probs)
        new_dist = Categorical(probs=new_probs)

        ref_kl = kl_divergence(new_dist, ref_dist)
        step_kl = kl_divergence(new_dist, old_dist)

        return ref_kl, step_kl

    def train(self, num_iterations):
        if self.start_epoch == 0:
            self.test_states = self.build_policy_test_states()
            
            self.ref_probs = self.evaluate_policy_batch(self.test_states)
            self.old_probs = self.ref_probs.clone()
            
            trackio.log(self.evaluate_games(), step=0)
            trackio.log(self.evaluate_policy_metrics(), step=0)

        for epoch in range(self.start_epoch + 1, num_iterations + 1):
            torch.cuda.reset_peak_memory_stats()

            torch.cuda.synchronize()
            start = time.perf_counter()

            train_states = self.collect_trajectories(self.config.hands_per_iteration)

            torch.cuda.synchronize()
            collect_time = time.perf_counter() - start
            
            if not train_states:
                continue

            torch.cuda.synchronize()
            start = time.perf_counter()

            loss, mean_reward, grad_norm, mean_entropy, total_steps = self.train_step(train_states)

            torch.cuda.synchronize()
            train_time = time.perf_counter() - start

            #torch.cuda.synchronize()
            #start = time.perf_counter()

            #new_probs = self.evaluate_policy_batch(test_states)

            #torch.cuda.synchronize()
            #eval_time = time.perf_counter() - start
            
            #old_probs_mean = old_probs.mean(dim=0)
            
            #ref_kl, step_kl = self.compute_kl(ref_probs, old_probs, new_probs)
            
            #old_probs = new_probs.clone()

            #new_probs_mean = new_probs.mean(dim=0)
            #all_actions = ["Call", "Raise", "Fold", "Check"]

            print(f"EPOCH {epoch}: Mean reward {mean_reward}; Loss {loss}")
            print(f"Grad norm {grad_norm}; Mean entropy {mean_entropy}")
            #print(f"Ref KL: mean {ref_kl.mean()}; max {ref_kl.max()}")
            #print(f"Step KL: mean {step_kl.mean()}; max {step_kl.max()}")
            #print("Probs change:")
            #for i in range(4):
            #    print(f"{all_actions[i]}: {old_probs_mean[i]} -> {new_probs_mean[i]} (diff {new_probs_mean[i] - old_probs_mean[i]})")
            #print(f"VRAM allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GiB")
            #print(f"VRAM peak: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
            #print(f"Steps: {total_steps}")
            #print(f"Hands: {self.config.hands_per_iteration}\n")
            #print(f"Collect: {collect_time:.1f}s")
            #print(f"Train: {train_time:.1f}s")
            #print(f"Train per step: {train_time / total_steps:.3f}s")
            #print(f"Eval: {eval_time:.1f}s")
            #rint(f"Total: {collect_time + train_time:.1f}s")
            print(f"VRAM peak reserved: {torch.cuda.max_memory_reserved() / 1024**3:.2f} GiB")
            print("\n\n")

            metrics = {
                "train/loss": loss,
                "train/mean_reward": mean_reward,
                "train/mean_entropy": mean_entropy,
                "train/grad_norm": grad_norm.item(),

                "performance/VRAM_peak": torch.cuda.max_memory_allocated() / 1024**3,
                "performance/collect_time": collect_time,
                "performance/train_time": train_time,
                "performance/train_per_step": train_time / total_steps,
            }

            if epoch % self.config.eval_every == 0:
                metrics.update(self.evaluate_games())

            if epoch % self.config.policy_eval_every == 0:
                metrics.update(self.evaluate_policy_metrics())

            trackio.log(metrics, step=epoch)

            if epoch % self.config.save_every == 0 or epoch == num_iterations:
                self.save_checkpoint(epoch)
            

    def save_checkpoint(self, epoch):
        save_dir = (
            Path(self.config.checkpoint_dir)
            / self.config.run_name
            / f"checkpoint-{epoch}"
        )
        save_dir.mkdir(parents=True, exist_ok=True)
        
        self.agent.model.save_pretrained(save_dir / "adapter")
        torch.save({
            "epoch": epoch,
            "optimizer": self.optimizer.state_dict(),
            "config": vars(self.config)
        }, save_dir / "trainer_state.pt")

        torch.save({
            "test_states": self.test_states,
            "ref_probs": self.ref_probs,
            "old_probs": self.old_probs
        }, save_dir / "test_states_probs.pt")

        print(f"Saved checkpoint-{epoch}!")

    def load_checkpoint(self, checkpoint_path):
        trainer_state = torch.load(
            checkpoint_path / "trainer_state.pt",
            map_location="cpu",
            weights_only=True
        )
        test_states = torch.load(
            checkpoint_path / "test_states_probs.pt",
            map_location="cpu",
            weights_only=True
        )

        self.optimizer.load_state_dict(trainer_state["optimizer"])
        self.start_epoch = trainer_state["epoch"]

        self.test_states = test_states["test_states"]
        self.ref_probs = test_states["ref_probs"].to(self.agent.model.device)
        self.old_probs = test_states["old_probs"].to(self.agent.model.device)

    @torch.no_grad()
    def evaluate_games(self):
        was_training = self.agent.model.training
        self.agent.model.eval()
        state = np.random.get_state()
        try:
            eval_runner = Runner([self.agent, self.opponent], seed=self.config.eval_seed)

            with torch.random.fork_rng():
                torch.manual_seed(self.config.eval_seed)
            
                results, history = eval_runner.run(self.config.eval_hands)
                agent_results = results[self.agent.name]
                
                total_wins = agent_results["total_wins"]
                total_losses = agent_results["total_losses"]
                total_draws = agent_results["total_draws"]
                total_payoff = agent_results["total_payoff"]
                mean_payoff = agent_results["mean_payoff"]

                bb100 = mean_payoff * 100
                win_rate = total_wins / self.config.eval_hands

                payoffs = np.array([h["payoffs"][self.player_id] for h in history])

                wins = payoffs[payoffs > 0]
                losses = payoffs[payoffs < 0]

                mean_win = wins.mean().item() if wins.size else 0.0
                mean_loss = losses.mean().item() if losses.size else 0.0
        finally:
            np.random.set_state(state)
            self.agent.model.train(was_training)
        
        return {
            "eval/bb100": bb100,
            "eval/win_rate": win_rate,
            "eval/mean_win": mean_win,
            "eval/mean_loss": mean_loss,
            "eval/total_payoff": total_payoff
        }

    @torch.no_grad()
    def evaluate_policy_metrics(self):
        new_probs = self.evaluate_policy_batch(self.test_states)
        ref_kl, step_kl = self.compute_kl(self.ref_probs, self.old_probs, new_probs)
        
        ref_kl_mean, step_kl_mean = ref_kl.mean().item(), step_kl.mean().item()
        ref_kl_max, step_kl_max = ref_kl.max().item(), step_kl.max().item()

        entropy = Categorical(probs=new_probs).entropy().mean().item()

        legal_actions = []
        for traj in self.test_states:
            for step in traj["steps"]:
                legal_actions.append(step["legal_actions"])

        legal_mask = torch.tensor([[int(i in legal) for i in range(self.agent.num_actions)] for legal in legal_actions], device=new_probs.device)

        mean_probs = (new_probs * legal_mask).sum(dim=0) / legal_mask.sum(dim=0)

        self.old_probs = new_probs

        return {
            "policy/ref_kl_mean": ref_kl_mean,
            "policy/ref_kl_max": ref_kl_max,
            "policy/step_kl_mean": step_kl_mean,
            "policy/step_kl_max": step_kl_max,
            "policy/entropy": entropy,
            "policy/call": mean_probs[0].item(),
            "policy/raise": mean_probs[1].item(),
            "policy/fold": mean_probs[2].item(),
            "policy/check": mean_probs[3].item(),
        }