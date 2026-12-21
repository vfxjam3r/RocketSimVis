from collections import deque
import copy
from dataclasses import dataclass
import json
import socket
from threading import Lock

from states import GameState, format_car_labels

CONTROL_IP = "127.0.0.1"
CONTROL_PORT = 9274

_control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def send_sim_control(payload: dict):
    try:
        _control_sock.sendto(json.dumps(payload).encode("utf-8"), (CONTROL_IP, CONTROL_PORT))
    except OSError:
        pass


@dataclass
class FrameEntry:
    seq: int
    sim_time: float
    state: GameState
    episode_rewards: list
    episode_totals: list
    blue_score: int = 0
    orange_score: int = 0


@dataclass(frozen=True)
class MatchEvent:
    seq: int
    sim_time: float
    category: str
    car_idx: int
    team_num: int
    car_label: str
    detail: str


@dataclass
class RenderSnapshot:
    state: GameState
    interp_ratio: float
    is_paused: bool
    is_live: bool
    frame_idx: int
    frame_count: int
    cur_sim_time: float
    total_sim_time: float
    playback_speed: float
    jumped: bool
    event_notice: str
    match_events: tuple
    episode_rewards: tuple
    episode_totals: tuple
    blue_score: int = 0
    orange_score: int = 0


class StateManager:
    MAX_HISTORY = 3600
    MAX_EVENTS = 2500

    DISCRETE_REWARDS = {
        "TouchBall",
        "StrongTouch",
        "AirTouch",
        "GoalAndConcede",
        "KickoffOnlyGoal",
        "GoalSpeed",
        "AirDribbleGoal",
        "DemoOrBump",
        "BoostPickup",
        "wave dash",
        "wall wavedash",
        "SupersonicBurst",
        "AirShot",
        "FlipReset",
        "FlipResetStrike",
    }

    PENALTY_REWARDS = {
        "SupersonicBoostWaste",
        "GroundedIdle",
    }

    def __init__(self):
        self.state: GameState = GameState()
        self.history: deque[FrameEntry] = deque(maxlen=self.MAX_HISTORY)
        self.match_events: list[MatchEvent] = []
        self._next_seq: int = 0
        self.paused: bool = False
        self.following_live: bool = True
        self.playback_idx: int = -1
        self.playback_speed: float = 1.0
        self.playback_interp: float = 1.0
        self._expecting_step: bool = False
        self._jumped: bool = False
        self._episode_rewards: list[dict] = []
        self._episode_totals: list[float] = []
        self._last_step_rewards: list[dict] = []
        self._last_step_order: list[list] = []
        self._last_step_totals: list[float] = []
        self._reset_next_episode: bool = False
        self._prev_reward_vals: dict[tuple[int, str], float] = {}
        self._peak_reward_vals: dict[str, float] = {}
        self._dense_cooldown_seq: dict[tuple[int, str], int] = {}
        self._highlighted_event: MatchEvent | None = None
        self._blue_score: int = 0
        self._orange_score: int = 0
        self._prev_goal_scored: bool = False

    def _record_event(self, seq: int, sim_time: float, category: str, car_idx: int, team_num: int, label: str, detail: str):
        self.match_events.append(
            MatchEvent(
                seq=seq,
                sim_time=sim_time,
                category=category,
                car_idx=car_idx,
                team_num=team_num,
                car_label=label,
                detail=detail,
            )
        )
        if len(self.match_events) > self.MAX_EVENTS:
            self.match_events = self.match_events[-self.MAX_EVENTS:]

    def push_live_json(self, j: dict, recv_time: float, recv_interval: float):
        self.state.read_from_json(j)
        self.state.recv_time = recv_time
        self.state.recv_interval = recv_interval

        if not self.history:
            sim_time = 0.0
        else:
            sim_time = self.history[-1].sim_time + (1.0 / 15.0)

        evicted = len(self.history) == self.MAX_HISTORY
        seq = self._next_seq
        self._next_seq += 1

        num_cars = len(self.state.car_states)
        teleported = any(car.phys.is_teleporting() for car in self.state.car_states)
        if self._reset_next_episode or teleported or len(self._episode_rewards) != num_cars:
            self._episode_rewards = [{} for _ in range(num_cars)]
            self._episode_totals = [0.0 for _ in range(num_cars)]
            self._last_step_rewards = [{} for _ in range(num_cars)]
            self._last_step_order = [[] for _ in range(num_cars)]
            self._last_step_totals = [0.0 for _ in range(num_cars)]
            self._prev_reward_vals = {
                k: v for k, v in self._prev_reward_vals.items() if k[0] < num_cars
            }
            if teleported or self._reset_next_episode:
                self._prev_reward_vals.clear()
            self._reset_next_episode = False

        for idx, car in enumerate(self.state.car_states):
            if car.has_rewards:
                ep_map = self._episode_rewards[idx]
                for name, val in car.rewards.items():
                    ep_map[name] = ep_map.get(name, 0.0) + val
                self._episode_totals[idx] += car.total_reward
                self._last_step_rewards[idx] = dict(car.rewards)
                self._last_step_order[idx] = list(car.reward_order)
                self._last_step_totals[idx] = car.total_reward
            elif self._last_step_rewards[idx]:
                car.rewards = dict(self._last_step_rewards[idx])
                car.reward_order = list(self._last_step_order[idx])
                car.total_reward = self._last_step_totals[idx]

        if self.state.goal_scored and not self._prev_goal_scored:
            scorer = self.state.scoring_team
            if scorer not in (0, 1):
                scorer = 1 if self.state.ball_state.next_pos.y < 0 else 0
            if scorer == 0:
                self._blue_score += 1
            elif scorer == 1:
                self._orange_score += 1
        self._prev_goal_scored = self.state.goal_scored

        if self.state.goal_scored:
            self._reset_next_episode = True

        ep_rewards_copy = [dict(m) for m in self._episode_rewards]
        ep_totals_copy = list(self._episode_totals)

        self.history.append(
            FrameEntry(
                seq=seq,
                sim_time=sim_time,
                state=copy.deepcopy(self.state),
                episode_rewards=ep_rewards_copy,
                episode_totals=ep_totals_copy,
                blue_score=self._blue_score,
                orange_score=self._orange_score,
            )
        )

        if evicted:
            if not self.following_live and self.playback_idx > 0:
                self.playback_idx -= 1
            oldest_seq = self.history[0].seq
            if self.match_events and self.match_events[0].seq < oldest_seq:
                self.match_events = [ev for ev in self.match_events if ev.seq >= oldest_seq]

        labels = format_car_labels(self.state.car_states)
        goal_event_logged = False

        for idx, car in enumerate(self.state.car_states):
            label = labels[idx]
            if car.wavedashed:
                speed_kph = car.phys.next_vel.length * (9.0 / 250.0)
                self._record_event(seq, sim_time, "Wavedash", idx, car.team_num, label, f"{speed_kph:.0f} kph")

            goal_rew = (
                car.rewards.get("GoalAndConcede", 0.0)
                if car.has_rewards
                else 0.0
            )
            if car.has_rewards and goal_rew == 0.0:
                goal_rew = car.rewards.get("KickoffOnlyGoal", 0.0)
            if car.events.get("goal") or goal_rew > 0.0 or (self.state.goal_scored and car.team_num == self.state.scoring_team):
                detail = f"{goal_rew:+.2f}" if goal_rew != 0.0 else "Scored"
                self._record_event(seq, sim_time, "Goal", idx, car.team_num, label, detail)
                goal_event_logged = True

            touch_rew = car.rewards.get("TouchBall", 0.0) if car.has_rewards else 0.0
            if car.ball_touched or touch_rew > 0.0:
                detail = f"{touch_rew:+.2f}" if touch_rew != 0.0 else "Touch"
                self._record_event(seq, sim_time, "TouchBall", idx, car.team_num, label, detail)

            for flag_key, cat_name, label_txt in (
                ("shot", "Shot / Save", "Shot"),
                ("save", "Shot / Save", "Save"),
                ("assist", "Shot / Save", "Assist"),
                ("demo", "Demo / Bump", "Demo"),
                ("bump", "Demo / Bump", "Bump"),
                ("boost_pickup", "BoostPickup", "Pickup"),
            ):
                if car.events.get(flag_key):
                    self._record_event(seq, sim_time, cat_name, idx, car.team_num, label, label_txt)

            if not car.has_rewards:
                continue

            for r_name in car.reward_order:
                val = car.rewards.get(r_name, 0.0)
                key = (idx, r_name)
                prev_val = self._prev_reward_vals.get(key, 0.0)
                self._prev_reward_vals[key] = val

                if r_name in ("TouchBall", "GoalAndConcede"):
                    continue

                if r_name in self.DISCRETE_REWARDS:
                    if val > 0.0 or (r_name == "DemoOrBump" and val != 0.0):
                        if r_name == "DemoOrBump" and (car.events.get("demo") or car.events.get("bump")):
                            continue
                        if r_name == "BoostPickup" and car.events.get("boost_pickup"):
                            continue
                        self._record_event(seq, sim_time, r_name, idx, car.team_num, label, f"{val:+.2f}")
                    continue

                if r_name in self.PENALTY_REWARDS:
                    last_seq = self._dense_cooldown_seq.get(key, -1000)
                    if val < -1e-4 and (prev_val >= -1e-4 or (val < prev_val and (seq - last_seq) >= 24)):
                        self._dense_cooldown_seq[key] = seq
                        self._record_event(seq, sim_time, r_name, idx, car.team_num, label, f"{val:+.2f}")
                    continue

                # Dense / continuous rewards: record onset or strong positive peaks cleanly
                peak = self._peak_reward_vals.get(r_name, 0.0)
                if val > peak:
                    self._peak_reward_vals[r_name] = val
                    peak = val

                last_seq = self._dense_cooldown_seq.get(key, -1000)
                if r_name == "InAir":
                    if val > 0.0 and prev_val <= 0.0 and (seq - last_seq) >= 8:
                        self._dense_cooldown_seq[key] = seq
                        self._record_event(seq, sim_time, r_name, idx, car.team_num, label, f"{val:+.2f}")
                else:
                    thresh = max(0.05, peak * 0.65)
                    if val >= thresh and val > prev_val and (seq - last_seq) >= 24:
                        self._dense_cooldown_seq[key] = seq
                        self._record_event(seq, sim_time, r_name, idx, car.team_num, label, f"{val:+.2f}")

        if self.state.goal_scored and not goal_event_logged:
            self._record_event(seq, sim_time, "Goal", -1, self.state.scoring_team, "Goal", "Goal Scored")

        if self._expecting_step:
            self.playback_idx = len(self.history) - 1
            self.playback_interp = 1.0
            self._expecting_step = False
        elif self.following_live and not self.paused:
            self.playback_idx = len(self.history) - 1
            self.playback_interp = 1.0

    def _event_notice_for_seq(self, seq: int) -> str:
        target = self._highlighted_event
        if target is not None:
            delta = target.seq - seq
            if delta == 0:
                return f"{target.category}! {target.car_label} ({target.detail})"
            if 0 < delta <= 8:
                return f"{target.category} ({target.car_label} {target.detail}) in {delta} frame(s)"
            if -10 <= delta < 0:
                return f"{target.category}! {target.car_label} ({target.detail})"

        for ev in reversed(self.match_events):
            delta = ev.seq - seq
            if delta < -6:
                break
            if ev.category not in ("Wavedash", "Goal", "TouchBall", "Shot / Save", "Demo / Bump"):
                continue
            if delta <= 0:
                return f"{ev.category}! {ev.car_label} ({ev.detail})"
        return ""

    def get_render_snapshot(self, cur_time: float, delta_time: float):
        jumped = self._jumped
        self._jumped = False
        need_send_play = False

        if not self.history:
            if not self.state.ball_state.has_rot:
                self.state.ball_state.rotate_with_ang_vel(delta_time)
            state_ref = self.state
            interp_denom = min(max(state_ref.recv_interval, 1e-6), 0.25)
            interp_ratio = min(max((cur_time - state_ref.recv_time) / interp_denom, 0.0), 1.0)
            return RenderSnapshot(
                state=copy.deepcopy(state_ref),
                interp_ratio=interp_ratio,
                is_paused=self.paused,
                is_live=True,
                frame_idx=0,
                frame_count=0,
                cur_sim_time=0.0,
                total_sim_time=0.0,
                playback_speed=self.playback_speed,
                jumped=jumped,
                event_notice="",
                match_events=(),
                episode_rewards=(),
                episode_totals=(),
            ), need_send_play

        count = len(self.history)
        total_sim_time = self.history[-1].sim_time

        if self.following_live and not self.paused:
            latest = self.history[-1]
            state_ref = latest.state
            if not state_ref.ball_state.has_rot:
                self.state.ball_state.rotate_with_ang_vel(delta_time)
                state_ref.ball_state.next_forward = self.state.ball_state.next_forward
                state_ref.ball_state.next_up = self.state.ball_state.next_up
            interp_denom = min(max(state_ref.recv_interval, 1e-6), 0.25)
            interp_ratio = min(max((cur_time - state_ref.recv_time) / interp_denom, 0.0), 1.0)
            return RenderSnapshot(
                state=state_ref,
                interp_ratio=interp_ratio,
                is_paused=False,
                is_live=True,
                frame_idx=count - 1,
                frame_count=count,
                cur_sim_time=latest.sim_time,
                total_sim_time=total_sim_time,
                playback_speed=self.playback_speed,
                jumped=jumped,
                event_notice=self._event_notice_for_seq(latest.seq),
                match_events=(),
                episode_rewards=tuple(latest.episode_rewards),
                episode_totals=tuple(latest.episode_totals),
                blue_score=latest.blue_score,
                orange_score=latest.orange_score,
            ), need_send_play

        idx = max(0, min(self.playback_idx, count - 1))
        self.playback_idx = idx

        if self.paused:
            entry = self.history[idx]
            return RenderSnapshot(
                state=entry.state,
                interp_ratio=1.0,
                is_paused=True,
                is_live=False,
                frame_idx=idx,
                frame_count=count,
                cur_sim_time=entry.sim_time,
                total_sim_time=total_sim_time,
                playback_speed=self.playback_speed,
                jumped=jumped,
                event_notice=self._event_notice_for_seq(entry.seq),
                match_events=(),
                episode_rewards=tuple(entry.episode_rewards),
                episode_totals=tuple(entry.episode_totals),
                blue_score=entry.blue_score,
                orange_score=entry.orange_score,
            ), need_send_play

        raw_interval = self.history[idx].state.recv_interval
        step_dt = raw_interval if (1.0 / 60.0) <= raw_interval <= 0.25 else (1.0 / 15.0)
        self.playback_interp += (max(delta_time, 0.0) * self.playback_speed) / step_dt
        while self.playback_interp >= 1.0 and self.playback_idx < count - 1:
            self.playback_interp -= 1.0
            self.playback_idx += 1
            raw_interval = self.history[self.playback_idx].state.recv_interval
            step_dt = raw_interval if (1.0 / 60.0) <= raw_interval <= 0.25 else (1.0 / 15.0)

        if self.playback_idx >= count - 1:
            self.following_live = True
            self.playback_interp = 1.0
            self._highlighted_event = None
            need_send_play = True

        entry = self.history[self.playback_idx]
        return RenderSnapshot(
            state=entry.state,
            interp_ratio=min(max(self.playback_interp, 0.0), 1.0),
            is_paused=False,
            is_live=self.following_live,
            frame_idx=self.playback_idx,
            frame_count=count,
            cur_sim_time=entry.sim_time,
            total_sim_time=total_sim_time,
            playback_speed=self.playback_speed,
            jumped=jumped,
            event_notice=self._event_notice_for_seq(entry.seq),
            match_events=(),
            episode_rewards=tuple(entry.episode_rewards),
            episode_totals=tuple(entry.episode_totals),
            blue_score=entry.blue_score,
            orange_score=entry.orange_score,
        ), need_send_play

    def toggle_pause(self):
        if not self.history:
            self.paused = not self.paused
            send_sim_control({"cmd": "pause" if self.paused else "play"})
            return

        if self.paused:
            self.paused = False
            if self.playback_idx >= len(self.history) - 1:
                self.following_live = True
                self.playback_interp = 1.0
                self._highlighted_event = None
                send_sim_control({"cmd": "play"})
            else:
                self.following_live = False
                self.playback_interp = 0.0
        else:
            self.paused = True
            self.following_live = False
            self.playback_idx = len(self.history) - 1 if self.playback_idx < 0 else self.playback_idx
            self.playback_interp = 1.0
            send_sim_control({"cmd": "pause"})

    def step_frames(self, delta: int):
        if not self.history:
            if delta > 0:
                self.paused = True
                self.following_live = False
                self._expecting_step = True
                send_sim_control({"cmd": "step", "count": 1})
            return

        self.paused = True
        self.following_live = False
        count = len(self.history)
        cur = count - 1 if self.playback_idx < 0 else max(0, min(self.playback_idx, count - 1))

        if delta > 0 and cur >= count - 1:
            self.playback_idx = count - 1
            self.playback_interp = 1.0
            self._expecting_step = True
            send_sim_control({"cmd": "step", "count": 1})
            return

        new_idx = max(0, min(count - 1, cur + delta))
        if abs(new_idx - cur) > 1:
            self._jumped = True
        self.playback_idx = new_idx
        self.playback_interp = 1.0
        send_sim_control({"cmd": "pause"})

    def seek_index(self, idx: int):
        if not self.history:
            return
        count = len(self.history)
        target = max(0, min(count - 1, idx))
        if abs(target - max(0, self.playback_idx)) > 1:
            self._jumped = True
        self.paused = True
        self.following_live = False
        self.playback_idx = target
        self.playback_interp = 1.0
        send_sim_control({"cmd": "pause"})

    def jump_to_event(self, event: MatchEvent, pre_roll_frames: int = 4):
        if not self.history:
            return
        self._highlighted_event = event
        oldest_seq = self.history[0].seq
        event_idx = event.seq - oldest_seq
        target_idx = max(0, min(len(self.history) - 1, event_idx - pre_roll_frames))
        self.seek_index(target_idx)

    def jump_to_wavedash(self, event_seq: int, pre_roll_frames: int = 4):
        for ev in self.match_events:
            if ev.seq == event_seq and ev.category == "Wavedash":
                self.jump_to_event(ev, pre_roll_frames=pre_roll_frames)
                return
        if not self.history:
            return
        oldest_seq = self.history[0].seq
        event_idx = event_seq - oldest_seq
        target_idx = max(0, min(len(self.history) - 1, event_idx - pre_roll_frames))
        self.seek_index(target_idx)

    def go_live(self):
        self.paused = False
        self.following_live = True
        if self.history:
            self.playback_idx = len(self.history) - 1
        self.playback_interp = 1.0
        self._jumped = True
        self._expecting_step = False
        self._highlighted_event = None
        send_sim_control({"cmd": "play"})

    def set_speed(self, speed: float):
        self.playback_speed = max(0.05, min(8.0, float(speed)))
        send_sim_control({"cmd": "speed", "value": self.playback_speed})


global_state_manager = StateManager()
global_state_mutex = Lock()
