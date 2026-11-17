from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import wandb
from rich import box
from rich.live import Live
from rich.table import Table

# header color for the live terminal table.
TITLE_COLOR = "[dodger_blue1]"


@dataclass
class RolloutStats:
    """
    reduced episode statistics for one rollout, consumed by the logger.
    """

    term_rewards: dict[str, float]
    avg_reward: float = 0.0
    min_reward: float = 0.0
    max_reward: float = 0.0
    std_reward: float = 0.0
    avg_entropy: float = 0.0
    num_episodes: int = 0


class EpisodeTracker:
    """
    accumulates per-env episode returns and per-term rewards, then reduces over
    every episode that finished during the rollout.
    """

    def __init__(
        self,
        num_envs: int,
        term_names,
        device: torch.device,
    ) -> None:
        self.term_names = list(term_names)
        self.num_terms = len(self.term_names)

        # per-env running returns, kept across rollouts so episodes longer than one
        # rollout still accumulate correctly.
        self.current_rewards = torch.zeros(num_envs, device=device)
        self.current_terms = torch.zeros(num_envs, self.num_terms, device=device)

        # totals since the last summarize(). float64 so the sum-of-squares variance
        # stays accurate; they are scalars, so the precision is free.
        self.count = torch.zeros((), dtype=torch.float64, device=device)
        self.ret_sum = torch.zeros((), dtype=torch.float64, device=device)
        self.ret_sq_sum = torch.zeros((), dtype=torch.float64, device=device)
        self.term_sum = torch.zeros(self.num_terms, dtype=torch.float64, device=device)
        self.ret_min = torch.full((), float("inf"), dtype=torch.float64, device=device)
        self.ret_max = torch.full((), -float("inf"), dtype=torch.float64, device=device)

        # mutated in place each summarize().
        self.last = RolloutStats(term_rewards={name: 0.0 for name in self.term_names})

    def record_step(
        self,
        reward: torch.Tensor,
        done: torch.Tensor,
        step_term_rewards: torch.Tensor,
    ) -> None:
        """
        accumulate one env step. `done` is a float mask over envs, and the
        per-term rewards are scaled so they sum to `reward`.
        """
        self.current_rewards += reward
        self.current_terms += step_term_rewards

        # fold in the envs that finished. the mask zeroes the rest, so they add
        # nothing to the totals.
        done_bool = done.bool()
        finished = self.current_rewards * done
        self.count += done.sum()
        self.ret_sum += finished.sum()
        self.ret_sq_sum += finished.square().sum()
        self.term_sum += (self.current_terms * done.unsqueeze(-1)).sum(0)

        inf = float("inf")
        self.ret_min.copy_(
            torch.minimum(
                self.ret_min, torch.where(done_bool, self.current_rewards, inf).min()
            )
        )
        self.ret_max.copy_(
            torch.maximum(
                self.ret_max, torch.where(done_bool, self.current_rewards, -inf).max()
            )
        )

        # zero only the finished envs, so each starts its next episode at 0.
        not_done = 1.0 - done
        self.current_rewards *= not_done
        self.current_terms *= not_done.unsqueeze(-1)

    @torch.compile
    def record_rollout(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        term_rewards: torch.Tensor,
    ) -> None:
        """Accumulate a fixed-length rollout in one compiled graph."""
        for step in range(rewards.shape[0]):
            self.record_step(rewards[step], dones[step], term_rewards[step])

    def summarize(self, avg_entropy: float) -> RolloutStats:
        """
        reduce the episodes finished since the last call into stats.
        """
        self.last.avg_entropy = avg_entropy

        # one host transfer for every accumulator rather than one per field.
        totals = torch.cat(
            [
                self.count.view(1),
                self.ret_sum.view(1),
                self.ret_sq_sum.view(1),
                self.ret_min.view(1),
                self.ret_max.view(1),
                self.term_sum,
            ]
        ).tolist()

        self.count.zero_()
        self.ret_sum.zero_()
        self.ret_sq_sum.zero_()
        self.term_sum.zero_()
        self.ret_min.fill_(float("inf"))
        self.ret_max.fill_(-float("inf"))

        n = int(totals[0])
        self.last.num_episodes = n
        if n == 0:
            # nothing finished this rollout; forward-fill the previous stats.
            return self.last

        ret_sum, ret_sq_sum, ret_min, ret_max = totals[1:5]
        mean = ret_sum / n
        if n > 1:
            # sample variance
            var = (ret_sq_sum - n * mean * mean) / (n - 1)
            std = max(var, 0.0) ** 0.5
        else:
            std = 0.0

        self.last.avg_reward = mean
        self.last.min_reward = ret_min
        self.last.max_reward = ret_max
        self.last.std_reward = std
        for i, name in enumerate(self.term_names):
            self.last.term_rewards[name] = totals[5 + i] / n

        return self.last


class ExtrasTracker:
    """
    averages the env's extras["log"] values over each rollout
    """

    def __init__(self) -> None:
        self.groups: dict[tuple[str, ...], ExtrasGroup] = {}
        self.last: dict[str, float] = {}

    def record(self, info) -> None:
        log = info.get("log")
        if log:
            keys = tuple(log)
            group = self.groups.get(keys)
            if group is None:
                group = self.groups[keys] = ExtrasGroup(log)
            group.record(log)

    def summarize(self) -> dict[str, float]:
        sums: dict[str, float] = {}
        counts: dict[str, int] = {}
        # per-key tensor totals, read back with one host transfer.
        parts: list[torch.Tensor] = []
        part_keys: list[str] = []

        for group in self.groups.values():
            if group.tensor_keys:
                rows = torch.stack(group.tensors).view(group.num_steps, -1)
                parts.append(rows.float().sum(0))
                part_keys += group.tensor_keys
            num_numbers = len(group.number_keys)
            for i, key in enumerate(group.number_keys):
                total = sum(group.numbers[i::num_numbers])
                sums[key] = sums.get(key, 0.0) + total
            for key in group.keys:
                counts[key] = counts.get(key, 0) + group.num_steps
        self.groups.clear()

        if parts:
            for key, total in zip(part_keys, torch.cat(parts).tolist()):
                sums[key] = sums.get(key, 0.0) + total

        for key, total in sums.items():
            self.last[extras_name(key)] = total / counts[key]
        return self.last


class ExtrasGroup:
    """
    the logged steps sharing one key set
    """

    def __init__(self, log: dict) -> None:
        self.keys = tuple(log)
        self.tensor_keys = [k for k, v in log.items() if isinstance(v, torch.Tensor)]
        self.number_keys = [k for k in log if k not in self.tensor_keys]
        self.num_steps = 0
        self.tensors: list[torch.Tensor] = []
        self.numbers: list[float] = []

    def record(self, log: dict) -> None:
        self.tensors.extend([log[key] for key in self.tensor_keys])
        self.numbers.extend([log[key] for key in self.number_keys])
        self.num_steps += 1


def extras_name(key: str) -> str:
    return key if "/" in key else f"Episode/{key}"


class TrainingLogger:
    """
    owns the wandb stream and the live terminal table for one training run.
    """

    def __init__(
        self,
        task: str,
        run_url: str | None,
        term_names,
        max_iterations: int,
        steps_per_rollout: int,
    ) -> None:
        self.task = task
        self.run_url = run_url
        self.term_names = list(term_names)
        self.max_iterations = max_iterations
        self.steps_per_rollout = steps_per_rollout

        self.perf_stats = {
            "steps": 0,
            "steps/s": 0.0,
            "Rollout Time": 0.0,
            "Preparation Time": 0.0,
            "Update Time": 0.0,
            "episodes": 0.0,
            "Runtime": 0.0,
            "Remaining Time": 0.0,
        }
        self.train_stats = {
            "lr": 0.0,
            "kl": 0.0,
            "entropy": 0.0,
            "Iteration": 0,
        }

        self.start_time = time.perf_counter()
        self.live = Live(
            self.table({name: 0.0 for name in self.term_names}),
            refresh_per_second=4,
        )

    def table(self, reward_rows: dict[str, float]):
        return generate_table(
            self.perf_stats, self.train_stats, reward_rows, self.task, self.run_url
        )

    def start(self) -> None:
        self.live.start()

    def stop(self) -> None:
        self.live.stop()

    def log_iteration(
        self,
        iteration: int,
        stats: RolloutStats,
        mean_kl: float,
        lr: float,
        rollout_time: float,
        update_time: float,
        *,
        preparation_time: float,
        warmup: bool,
        env_metrics: dict[str, float],
    ) -> None:
        """
        log one iteration to wandb and refresh the terminal table. `iteration`
        is zero-based for wandb; the table shows it one-based.
        """
        logging_dict = {
            "train/avg_reward": stats.avg_reward,
            "train/min_reward": stats.min_reward,
            "train/max_reward": stats.max_reward,
            "train/std_reward": stats.std_reward,
            "train/kl": mean_kl,
            "train/lr": lr,
            "train/episodes": stats.num_episodes,
            "train/avg_entropy": stats.avg_entropy,
            "perf/rollout_time": rollout_time,
            "perf/update_time": update_time,
            "perf/preparation_time": preparation_time,
            "perf/warmup": warmup,
        }
        for name in self.term_names:
            logging_dict[f"rewards/{name}"] = stats.term_rewards[name]
        logging_dict.update(env_metrics)

        wandb.log(logging_dict, step=iteration)

        # aggregate rows for the TUI, added after wandb.log so they aren't logged.
        reward_rows = dict(stats.term_rewards)
        reward_rows["Mean Reward"] = stats.avg_reward
        reward_rows["Max Reward"] = stats.max_reward

        perf = self.perf_stats
        perf["steps"] += self.steps_per_rollout
        perf["Runtime"] = time.perf_counter() - self.start_time
        perf["steps/s"] = perf["steps"] / perf["Runtime"]
        perf["Rollout Time"] = rollout_time
        perf["Preparation Time"] = preparation_time
        perf["Update Time"] = update_time
        perf["episodes"] += stats.num_episodes
        perf["Remaining Time"] = (
            (self.max_iterations - (iteration + 1))
            * self.steps_per_rollout
            / perf["steps/s"]
        )

        self.train_stats["lr"] = lr
        self.train_stats["kl"] = mean_kl
        self.train_stats["entropy"] = stats.avg_entropy
        self.train_stats["Iteration"] = iteration + 1

        self.live.update(self.table(reward_rows))


def generate_table(
    perf_dict: dict,
    train_dict: dict,
    rewards_dict: dict,
    title: str,
    run_url: str | None = None,
) -> Table:
    """
    Make table for display in terminal of current training run.
    """

    if run_url:
        title = f"[link={run_url}]{title} (WandB)[/link]"

    # outer table, allows title within table.
    main_table = Table(
        box=box.ROUNDED,
        show_header=False,
        border_style="magenta",
    )
    main_table.add_column(justify="center")
    main_table.add_row(TITLE_COLOR + title)
    main_table.add_section()

    # performance metrics (throughput / progress) and training metrics
    perf_table = build_metric_table("Performance", perf_dict)
    train_table = build_metric_table("Training", train_dict)

    # reward terms and average values over recent episodes.
    reward_table = Table(box=None, show_edge=False, border_style="cyan", expand=True)
    reward_table.add_column(TITLE_COLOR + "Reward Terms", style="white", width=40)
    reward_table.add_column(
        TITLE_COLOR + "Value", justify="right", style="white", width=12
    )

    # adds and formats rewards within the rewards_dict passed in.
    for key, value in rewards_dict.items():
        reward_table.add_row(key, format_values(key, value))

    # stack the two metric tables vertically on the left.
    left_stack = Table.grid(padding=(1, 0))
    left_stack.add_row(perf_table)
    left_stack.add_row(train_table)

    # reward terms on the right.
    right_stack = Table.grid(padding=(1, 0))
    right_stack.add_row(reward_table)

    inner_grid = Table.grid(padding=4)
    inner_grid.add_row(left_stack, right_stack)

    main_table.add_row(inner_grid)

    return main_table


def build_metric_table(header: str, stats_dict: dict) -> Table:
    """
    Build an inner two-column table (metric name, value) under a header.
    """

    table = Table(box=None, show_edge=False, border_style="cyan", expand=True)
    table.add_column(TITLE_COLOR + header, style="white", width=14)
    table.add_column(TITLE_COLOR + "Value", justify="right", style="white", width=12)

    for key, value in stats_dict.items():
        table.add_row(key, format_values(key, value))

    return table


def format_values(name, value):
    if name in ("Runtime", "Remaining Time"):
        if value > 60:
            return f"{value // 60:.0f}m {value % 60:.0f}s"
        return f"{value:.0f}s"
    if name in ("Rollout Time", "Preparation Time", "Update Time"):
        if value >= 1:
            return f"{value:.2f}s"
        return f"{value * 1000:.0f}ms"
    abs_val = abs(value)
    if abs_val >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs_val >= 1_000:
        return f"{value / 1_000:.2f}K"
    return f"{value:.6f}".rstrip("0").rstrip(".")
