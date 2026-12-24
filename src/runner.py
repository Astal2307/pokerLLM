from pprint import pprint

from tqdm.auto import tqdm

import rlcard

import numpy as np

if __package__:
    from .agents.random_agent import RandomAgent
else:
    from agents.random_agent import RandomAgent


class Runner:
    def __init__(self, agents, seed=42):
        self.agents = agents
        self.seed = seed
        np.random.seed(self.seed)

        self.env = rlcard.make(
            'limit-holdem', 
            config={'seed': self.seed, 'allow_step_back': True, 'game_num_players': len(self.agents)}
        )
        self.env.set_agents(self.agents)

        for player_id, agent in enumerate(self.agents):
            agent.player_id = player_id

    def play_hand(self):
        for agent in self.agents:
            agent.infos = []

        trajectories, payoffs = self.env.run(is_training=False)

        infos = [agent.infos.copy() for agent in self.agents]

        return trajectories, payoffs, infos

    def run(self, num_hands, pbar=False):
        results = {f"{agent.name}": {
            "total_wins": 0,
            "total_losses": 0,
            "total_draws": 0,
            "total_payoff": 0,
            "mean_payoff": 0,   
        } for agent in self.agents}

        history = []
        if pbar:
            progress = tqdm(total=num_hands, desc="Playing")
        for hand_id in range(num_hands):
            trajectories, payoffs, infos = self.play_hand()
            history.append({
                "hand_id": hand_id,
                "payoffs": payoffs.tolist(),
                "infos": infos,
            })
            for agent, payoff in zip(self.agents, payoffs):
                stats = results[agent.name]

                stats["total_payoff"] += payoff

                if payoff > 0:
                    stats["total_wins"] += 1
                elif payoff < 0:
                    stats["total_losses"] += 1
                else:
                    stats["total_draws"] += 1
            if pbar:
                progress.update(1)

        for stats in results.values():
            stats["mean_payoff"] = stats["total_payoff"] / num_hands

        return results, history


if __name__ == "__main__":
    agents = [RandomAgent(4, "Agent 1"), RandomAgent(4, "Agent 2")]

    runner = Runner(agents)
    results = runner.run(10000)

    pprint(results)
