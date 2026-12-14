"""Replace BasicBot with a model implementing Policy.act(observation) -> Action.

Policies receive the same full observation written to the recorder, before the
selected action is applied. No pygame import is needed for state-based training.
"""
from collections import deque
import math
import random
from typing import Protocol
from .simulation import Action, clamp


class Policy(Protocol):
    def act(self, observation: dict) -> Action: ...


class BasicBot:
    """Explore the city's roads, favoring untraveled segments at junctions."""

    CRUISE_SPEED = 160
    TURN_SPEED = 60
    LANE_OFFSET = 20
    LOOKAHEAD = 38

    def __init__(self):
        self.segment = None
        self.visited_roads = set()

    def _start(self, observation):
        city = observation['world']['city']
        self.segment = observation['segment']
        self.random = random.Random(f"{city['seed']}:{self.segment}")
        self.visited_roads.clear()
        self.road_count = len(city['roads'])
        self.junctions = {}
        self.neighbors = {}
        for road in city['roads']:
            a, b = tuple(road['start']), tuple(road['end'])
            for node, neighbor in ((a, b), (b, a)):
                self.junctions[node] = (city['x_streets'][node[0]], city['y_streets'][node[1]])
                self.neighbors.setdefault(node, []).append(neighbor)

        p = observation['car']
        self.last_position = (p['x'], p['y'])
        self.last_progress = observation['simulation_time_s']
        self.reverse_until = None
        self.avoid_road = None
        self._join(self.last_position)

    def _join(self, position):
        self.passing = None
        self.target = min(self.junctions, key=lambda node: math.dist(self.junctions[node], position))
        self.previous = None
        self.following = self._choose_next(self.target, None)

    @staticmethod
    def _road(a, b):
        return tuple(sorted((a, b)))

    def _choices(self, node, previous):
        choices = [other for other in self.neighbors[node]
                   if other != previous and self._road(node, other) != self.avoid_road]
        self.random.shuffle(choices)
        return choices

    def _choose_next(self, node, previous):
        choices = self._choices(node, previous)
        fallback = choices[0] if choices else previous or self.neighbors[node][0]
        if len(self.visited_roads) == self.road_count:
            return fallback
        incoming = self._road(node, previous) if previous is not None else None
        for other in choices:
            if self._road(node, other) not in self.visited_roads:
                return other

        # When this junction is explored, take a shortest route to an
        # unexplored road. Random ordering breaks ties between equal routes.
        seen = {node, *choices}
        queue = deque((other, other) for other in choices)
        if previous is not None and incoming != self.avoid_road:
            queue.append((previous, previous))
            seen.add(previous)
        while queue:
            current, first = queue.popleft()
            for other in self._choices(current, None):
                road = self._road(current, other)
                if road != incoming and road not in self.visited_roads:
                    return first
                if other not in seen:
                    queue.append((other, first))
                    seen.add(other)
        return fallback

    def _direction(self, a, b):
        ax, ay = self.junctions[a]
        bx, by = self.junctions[b]
        distance = math.hypot(bx-ax, by-ay)
        return (bx-ax)/distance, (by-ay)/distance

    def _advance(self, keep_pass=False):
        if not keep_pass:
            self.passing = None
        if self.previous is not None:
            self.visited_roads.add(self._road(self.previous, self.target))
        self.previous, self.target = self.target, self.following
        self.following = self._choose_next(self.target, self.previous)

    def _recover(self, position, now):
        """Back out of a jam and temporarily route around the blocked road."""
        if self.avoid_road is not None and now >= self.retry_at:
            self.avoid_road = None
        if self.reverse_until is not None:
            if now < self.reverse_until:
                return True
            self.reverse_until = None
            self._join(position)
            self.last_position, self.last_progress = position, now
        if math.dist(position, self.last_position) > 12:
            self.last_position, self.last_progress = position, now
        if now-self.last_progress < 2.5:
            return False
        if self.previous is not None:
            self.avoid_road = self._road(self.previous, self.target)
            self.retry_at = now+45
        self.reverse_until = now+1.5
        return True

    def _pass(self, traffic, position, junction, direction, remaining, straight_runway):
        """Use the left lane to pass a slow car on an open stretch."""
        x, y = position
        tx, ty = junction
        ax, ay = direction
        lane = self.LANE_OFFSET
        lead = None
        lead_distance = 95
        lead_speed = 0
        passing_distance = None
        left_traffic = []
        behind_clear = True
        merge_clear = True
        junction_clear = True
        for obj in traffic:
            ahead = (obj['x']-x)*ax + (obj['y']-y)*ay
            lateral = (obj['y']-ty)*ax - (obj['x']-tx)*ay
            speed = obj['vx']*ax + obj['vy']*ay
            if abs(lateral) < 110 and abs((obj['x']-tx)*ax+(obj['y']-ty)*ay) < 38:
                if abs(obj['vy']*ax-obj['vx']*ay) > 15:
                    junction_clear = False
            if obj['id'] == self.passing:
                passing_distance = ahead
            if abs(lateral+lane) < 22 and ahead > -45:
                left_traffic.append((ahead, speed))
            if abs(lateral-lane) < 16:
                if -60 < ahead <= 0:
                    behind_clear = False
                if -38 < ahead < 32:
                    merge_clear = False
                if 0 < ahead < lead_distance:
                    lead, lead_distance, lead_speed = obj['id'], ahead, speed

        if junction_clear:
            remaining += straight_runway
        if passing_distance is not None and passing_distance < 130 and remaining > 30:
            left_clear = all(ahead > 115 for ahead, _ in left_traffic)
            if (passing_distance > -42 and left_clear) or (not merge_clear and not self.pass_needs_room):
                self.pass_needs_room = self.pass_needs_room and passing_distance < 55
                if not self.pass_needs_room or behind_clear:
                    return True
        self.passing = None
        if lead is None or not -10 <= lead_speed < self.CRUISE_SPEED-35:
            return False
        needs_room = lead_distance < 42 and lead_speed < 20
        if needs_room and not behind_clear:
            return False

        # Estimate the lane change, time to pull clear, and space to merge.
        lane_change_time = 1.6 if needs_room else .6
        lead_gap = max(55, lead_distance) if needs_room else lead_distance
        passing_time = (lead_gap+42+lead_speed*lane_change_time)/(self.CRUISE_SPEED-lead_speed)
        travel = 30 + passing_time*self.CRUISE_SPEED
        if remaining < travel+40:
            return False
        for ahead, speed in left_traffic:
            if ahead <= travel + max(0, -speed)*(lane_change_time+passing_time) + 40:
                return False
        self.passing = lead
        self.pass_needs_room = needs_room
        return True

    def act(self, observation):
        if observation['segment'] != self.segment:
            self._start(observation)
        p = observation['car']
        x, y = p['x'], p['y']
        if self._recover((x, y), observation['simulation_time_s']):
            return Action(brake_reverse=True)
        tx, ty = self.junctions[self.target]
        bx, by = self._direction(self.target, self.following)
        speed = math.hypot(p['vx'], p['vy'])
        traffic = [obj for obj in observation['world']['objects']
                   if obj['type'] == 'traffic' and obj['active']]
        if self.previous is None:
            if math.hypot(tx-x, ty-y) < 24:
                self._advance()
                return self.act(observation)
            aim_x, aim_y = tx, ty
            target_speed = self.TURN_SPEED
        else:
            ax, ay = self._direction(self.previous, self.target)
            # Follow the right lane. At a corner the intersection of the two
            # lane centerlines sets the point around which the car turns.
            lane = self.LANE_OFFSET
            corner = ax*by-ay*bx
            u_turn = self.following == self.previous
            straight = not corner and not u_turn
            shift = -corner*lane
            end_x, end_y = tx-ay*lane+ax*shift, ty+ax*lane+ay*shift
            remaining = (end_x-x)*ax + (end_y-y)*ay
            crossing = abs((end_y-y)*ax - (end_x-x)*ay) < (65 if straight and self.passing else 38)
            turn_distance = 22 if u_turn else 24 if corner else 10
            if crossing and remaining < turn_distance:
                self._advance(keep_pass=straight)
                return self.act(observation)
            lookahead = self.LOOKAHEAD if not corner and not u_turn else min(self.LOOKAHEAD, max(12, remaining))
            aim_x, aim_y = end_x-ax*(remaining-lookahead), end_y-ay*(remaining-lookahead)
            target_speed = self.CRUISE_SPEED
            if corner or u_turn:
                target_speed = min(target_speed, math.sqrt(self.TURN_SPEED**2 + 140*max(0, remaining-36)))
            straight_runway = math.dist((tx, ty), self.junctions[self.following]) if straight else 0
            if traffic and self._pass(traffic, (x, y), (tx, ty), (ax, ay), remaining, straight_runway):
                if self.pass_needs_room:
                    return Action(brake_reverse=True)
                if p['vx']*ax + p['vy']*ay < -1:
                    return Action(accelerate=True)
                aim_x += 2*ay*lane
                aim_y -= 2*ax*lane

        c, s = math.cos(p['a']), math.sin(p['a'])
        heading = math.atan2(aim_y-y, aim_x-x)-p['a']
        error = math.atan2(math.sin(heading), math.cos(heading))
        if abs(error) > .45:
            target_speed = min(target_speed, self.TURN_SPEED)
        for obj in traffic:
            center = obj['relative_center']
            forward, right = center['forward'], center['right']
            if 0 < forward < max(45, speed*.9) and abs(right) < 17:
                lead_speed = obj['vx']*c + obj['vy']*s
                target_speed = min(target_speed, max(0, lead_speed + (forward-36)*1.6))
        forward_speed = p['vx']*c + p['vy']*s
        return Action(accelerate=speed < target_speed-3,
                      brake_reverse=speed > target_speed+4 and forward_speed > 5,
                      steering=clamp(error*2.2, -1, 1))
