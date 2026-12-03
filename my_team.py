# baseline_team.py
# ---------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


# baseline_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

import random
from collections import deque
import contest.util as util
from contest.capture_agents import CaptureAgent
from contest.game import Directions
from contest.util import nearest_point


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='OffensiveReflexAgent', second='DefensiveReflexAgent', num_training=0):
    """
    This function should return a list of two agents that will form the
    team, initialized using firstIndex and secondIndex as their agent
    index numbers.  isRed is True if the red team is being created, and
    will be False if the blue team is being created.

    As a potentially helpful development aid, this function can take
    additional string-valued keyword arguments ("first" and "second" are
    such arguments in the case of this function), which will come from
    the --redOpts and --blueOpts command-line arguments to capture.py.
    For the nightly contest, however, your team will be created without
    any extra arguments, so you should make sure that the default
    behavior is what you want for the nightly contest.
    """
    return [eval(first)(first_index), eval(second)(second_index)]


##########
# Agents #
##########

class ReflexCaptureAgent(CaptureAgent):
    """Shared reflex logic with deterministic tie-breaking."""

    _precalc_ready = False
    _adjacency = {}
    _all_pairs = {}
    _dead_end_depth = {}
    _dead_end_component = {}
    _dead_end_exits = {}
    _team_indices = set()

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.initial_timeleft = 1200

    def register_initial_state(self, game_state):
        self.start = game_state.get_agent_position(self.index)
        self.initial_timeleft = getattr(game_state.data, 'timeleft', 1200)
        CaptureAgent.register_initial_state(self, game_state)
        ReflexCaptureAgent._team_indices = set(self.get_team(game_state))
        if not ReflexCaptureAgent._precalc_ready:
            self._build_precomputed_maps(game_state)
            ReflexCaptureAgent._precalc_ready = True

    def _build_precomputed_maps(self, game_state):
        walls = game_state.get_walls()
        width = game_state.data.layout.width
        height = game_state.data.layout.height

        positions = []
        adjacency = {}
        for x in range(width):
            for y in range(height):
                if walls[x][y]:
                    continue
                pos = (x, y)
                positions.append(pos)
                neighbors = []
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < width and 0 <= ny < height and not walls[nx][ny]:
                        neighbors.append((nx, ny))
                adjacency[pos] = neighbors

        all_pairs = {}
        for src in positions:
            dists = {src: 0}
            queue = deque([src])
            while queue:
                cur = queue.popleft()
                for nxt in adjacency[cur]:
                    if nxt not in dists:
                        dists[nxt] = dists[cur] + 1
                        queue.append(nxt)
            all_pairs[src] = dists

        degrees = {p: len(adjacency[p]) for p in positions}
        removed = set()
        depth = {p: 0 for p in positions}
        queue = deque([p for p in positions if degrees[p] <= 1])
        for leaf in queue:
            depth[leaf] = 1

        while queue:
            node = queue.popleft()
            if node in removed:
                continue
            removed.add(node)
            node_depth = max(1, depth[node])
            for nxt in adjacency[node]:
                if nxt in removed:
                    continue
                degrees[nxt] -= 1
                if depth[nxt] < node_depth + 1:
                    depth[nxt] = node_depth + 1
                if degrees[nxt] == 1:
                    queue.append(nxt)

        component = {}
        visited = set()
        comp_id = 0
        for pos in positions:
            if depth[pos] <= 0 or pos in visited:
                continue
            comp_id += 1
            bfs = deque([pos])
            visited.add(pos)
            component[pos] = comp_id
            while bfs:
                cur = bfs.popleft()
                for nxt in adjacency[cur]:
                    if nxt in visited or depth[nxt] <= 0:
                        continue
                    visited.add(nxt)
                    component[nxt] = comp_id
                    bfs.append(nxt)

        dead_end_exits = {}
        for pos, comp in component.items():
            for nbr in adjacency.get(pos, []):
                if component.get(nbr) != comp:
                    dead_end_exits.setdefault(comp, set()).add(pos)

        ReflexCaptureAgent._adjacency = adjacency
        ReflexCaptureAgent._all_pairs = all_pairs
        ReflexCaptureAgent._dead_end_depth = depth
        ReflexCaptureAgent._dead_end_component = component
        ReflexCaptureAgent._dead_end_exits = {
            comp: sorted(list(exits)) for comp, exits in dead_end_exits.items()
        }

    def fast_distance(self, pos1, pos2):
        if pos1 is None or pos2 is None:
            return 9999
        p1 = (int(pos1[0]), int(pos1[1]))
        p2 = (int(pos2[0]), int(pos2[1]))
        if p1 in ReflexCaptureAgent._all_pairs:
            return ReflexCaptureAgent._all_pairs[p1].get(p2, 9999)
        return self.get_maze_distance(pos1, pos2)

    def nearest_enemy_ghost_distance(self, game_state, pos, include_scared=False):
        dists = []
        for enemy_index in self.get_opponents(game_state):
            enemy_state = game_state.get_agent_state(enemy_index)
            enemy_pos = enemy_state.get_position()
            if enemy_pos is None or enemy_state.is_pacman:
                continue
            if not include_scared and enemy_state.scared_timer > 0:
                continue
            dists.append(self.fast_distance(pos, enemy_pos))
        return min(dists) if dists else 9999

    def is_lockdown_mode(self, game_state):
        time_left = getattr(game_state.data, 'timeleft', 1200)
        return self.get_score(game_state) >= 8 and time_left <= 220

    def is_comeback_mode(self, game_state):
        time_left = getattr(game_state.data, 'timeleft', 1200)
        return self.get_score(game_state) <= 0 and time_left <= 500

    def plies_elapsed(self, game_state):
        time_left = getattr(game_state.data, 'timeleft', self.initial_timeleft)
        return max(0, self.initial_timeleft - time_left)

    def is_opening_phase(self, game_state):
        return self.plies_elapsed(game_state) <= 80

    def is_tiebreak_push_mode(self, game_state):
        time_left = getattr(game_state.data, 'timeleft', 1200)
        return self.get_score(game_state) == 0 and time_left <= 220

    def get_home_side_dead_end_exits(self, game_state):
        exits = []
        for positions in ReflexCaptureAgent._dead_end_exits.values():
            for pos in positions:
                if game_state.is_on_red_team(self.index):
                    if pos[0] < game_state.data.layout.width // 2:
                        exits.append(pos)
                else:
                    if pos[0] >= game_state.data.layout.width // 2:
                        exits.append(pos)
        return exits

    def action_enters_too_deep_dead_end(self, game_state, action):
        my_state = game_state.get_agent_state(self.index)
        if not my_state.is_pacman:
            return False

        successor = self.get_successor(game_state, action)
        next_pos = successor.get_agent_state(self.index).get_position()
        if next_pos is None:
            return False

        next_pos = (int(next_pos[0]), int(next_pos[1]))
        depth = ReflexCaptureAgent._dead_end_depth.get(next_pos, 0)
        if depth <= 0:
            return False

        nearest_ghost = self.nearest_enemy_ghost_distance(successor, next_pos)
        if nearest_ghost == 9999:
            return False

        # Never commit too deep into dead-end corridors unless a capsule exists there.
        if depth <= max(1, nearest_ghost // 2):
            return False

        comp_id = ReflexCaptureAgent._dead_end_component.get(next_pos)
        if comp_id is None:
            return True

        capsules = self.get_capsules(successor)
        for capsule in capsules:
            cap = (int(capsule[0]), int(capsule[1]))
            if ReflexCaptureAgent._dead_end_component.get(cap) == comp_id:
                return False
        return True

    def choose_action(self, game_state):
        actions = game_state.get_legal_actions(self.index)
        if not actions:
            return Directions.STOP

        safe_actions = [a for a in actions if not self.action_enters_too_deep_dead_end(game_state, a)]
        if safe_actions:
            actions = safe_actions

        values = [self.evaluate(game_state, action) for action in actions]
        best_value = max(values)
        best_actions = [action for action, value in zip(actions, values)
                        if abs(value - best_value) < 1e-6]

        # Deterministic tie-breaking avoids the baseline's random oscillation.
        reverse = Directions.REVERSE[
            game_state.get_agent_state(self.index).configuration.direction
        ]
        best_actions = [action for action in best_actions
                        if action != Directions.STOP and action != reverse]
        if not best_actions:
            best_actions = [action for action, value in zip(actions, values)
                            if abs(value - best_value) < 1e-6]
        if not best_actions:
            return Directions.STOP

        # A controlled random tie-break helps avoid deterministic stalemates.
        return random.choice(best_actions)

    def get_successor(self, game_state, action):
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos is not None and pos != nearest_point(pos):
            return successor.generate_successor(self.index, action)
        return successor

    def evaluate(self, game_state, action):
        features = self.get_features(game_state, action)
        weights = self.get_weights(game_state, action)
        return features * weights

    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)
        features['successor_score'] = self.get_score(successor)
        return features

    def get_weights(self, game_state, action):
        return {'successor_score': 1.0}

    def get_home_positions(self, game_state):
        """Return walkable positions on our own side, especially near the border."""
        width = game_state.data.layout.width
        height = game_state.data.layout.height
        walls = game_state.get_walls()

        if self.red:
            own_x = range(0, width // 2)
            border_x = width // 2 - 1
        else:
            own_x = range(width // 2, width)
            border_x = width // 2

        positions = []
        for x in own_x:
            for y in range(height):
                if not walls[x][y]:
                    if x == border_x:
                        positions.append((x, y))

        if not positions:
            for x in own_x:
                for y in range(height):
                    if not walls[x][y]:
                        positions.append((x, y))
        return positions

    def nearest_distance(self, position, targets):
        if position is None or not targets:
            return 9999
        distances = []
        for target in targets:
            try:
                distances.append(self.get_maze_distance(position, target))
            except Exception:
                pass
        return min(distances) if distances else 9999


class OffensiveReflexAgent(ReflexCaptureAgent):
    """Aggressive agent with carry, threat, capsule and return-home awareness."""

    def dynamic_return_urgency(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        if not my_state.is_pacman:
            return 0

        my_pos = my_state.get_position()
        if my_pos is None:
            return 0

        carrying = getattr(my_state, 'num_carrying', 0)
        ghost_dist = self.nearest_enemy_ghost_distance(game_state, my_pos)
        danger = 0 if ghost_dist == 9999 else max(0, 6 - ghost_dist)
        return carrying * 2 + danger * 2

    def should_return_home(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        carrying = getattr(my_state, 'num_carrying', 0)

        if not my_state.is_pacman:
            return False

        if self.is_lockdown_mode(game_state):
            return True

        if self.is_tiebreak_push_mode(game_state):
            return carrying >= 2

        if carrying >= 6:
            return True

        if len(self.get_food(game_state).as_list()) <= 2:
            return True

        my_pos = my_state.get_position()
        if my_pos is None:
            return False

        if self.nearest_enemy_ghost_distance(game_state, my_pos) <= 2:
            return True

        return self.dynamic_return_urgency(game_state) >= 14

    def choose_action(self, game_state):
        # Endgame and risky Pacman states return to the nearest home position.
        return super().choose_action(game_state)

    def get_features(self, game_state, action):
        features = util.Counter()
        previous_state = game_state.get_agent_state(self.index)
        successor = self.get_successor(game_state, action)
        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()
        return_home = self.should_return_home(game_state)
        lockdown = self.is_lockdown_mode(game_state)
        opening = self.is_opening_phase(game_state)
        tiebreak_push = self.is_tiebreak_push_mode(game_state)

        if lockdown:
            features['on_home'] = 0 if my_state.is_pacman else 1
            if my_state.is_pacman and my_pos is not None:
                features['distance_to_home'] = self.nearest_distance(
                    my_pos, self.get_home_positions(successor)
                )

            enemies = [successor.get_agent_state(i) for i in self.get_opponents(successor)]
            invaders = [a for a in enemies if a.is_pacman and a.get_position() is not None]
            features['num_invaders'] = len(invaders)
            if invaders and my_pos is not None:
                features['invader_distance'] = min(
                    self.fast_distance(my_pos, invader.get_position()) for invader in invaders
                )

            if action == Directions.STOP:
                features['stop'] = 1
            reverse = Directions.REVERSE[
                game_state.get_agent_state(self.index).configuration.direction
            ]
            if action == reverse:
                features['reverse'] = 1
            return features

        if self.is_comeback_mode(game_state):
            features['comeback_mode'] = 1

        food_list = self.get_food(successor).as_list()
        features['successor_score'] = -len(food_list)

        if len(food_list) > 0 and my_pos is not None:
            features['distance_to_food'] = self.nearest_distance(my_pos, food_list)
        else:
            features['distance_to_food'] = 0

        home_positions = self.get_home_positions(successor)
        carrying = getattr(my_state, 'num_carrying', 0)
        if return_home and my_state.is_pacman and my_pos is not None:
            features['distance_to_home'] = self.nearest_distance(my_pos, home_positions)
            features['carry_value'] = carrying
            features['return_urgency'] = self.dynamic_return_urgency(game_state)
        else:
            features['distance_to_home'] = 0
            features['carry_value'] = 0
            features['return_urgency'] = 0

        features['be_pacman'] = 1 if my_state.is_pacman else 0
        features['opening_mode'] = 1 if opening else 0
        features['tiebreak_push'] = 1 if tiebreak_push else 0
        prev_carrying = getattr(previous_state, 'num_carrying', 0)
        if previous_state.is_pacman and not my_state.is_pacman and prev_carrying > 0:
            features['deposit_food'] = prev_carrying

        enemy_distances = []
        for enemy_index in self.get_opponents(successor):
            enemy = successor.get_agent_state(enemy_index)
            enemy_pos = enemy.get_position()
            if (my_pos is not None and enemy_pos is not None
                    and not enemy.is_pacman and enemy.scared_timer <= 0):
                try:
                    enemy_distances.append(self.fast_distance(my_pos, enemy_pos))
                except Exception:
                    pass

        if enemy_distances:
            min_enemy_distance = min(enemy_distances)
            features['enemy_distance'] = min_enemy_distance
            if my_state.is_pacman:
                features['danger'] = max(0, 4 - min_enemy_distance)
        else:
            features['enemy_distance'] = 50
            features['danger'] = 0

        capsules = self.get_capsules(successor)
        if enemy_distances and min(enemy_distances) < 8:
            features['capsule_distance'] = self.nearest_distance(my_pos, capsules)
        else:
            features['capsule_distance'] = 50

        if action == Directions.STOP:
            features['stop'] = 1
        reverse = Directions.REVERSE[
            game_state.get_agent_state(self.index).configuration.direction
        ]
        if action == reverse:
            features['reverse'] = 1

        return features

    def get_weights(self, game_state, action):
        if self.is_lockdown_mode(game_state):
            return {
                'on_home': 180,
                'distance_to_home': -45,
                'num_invaders': -700,
                'invader_distance': -28,
                'stop': -100,
                'reverse': -4,
            }

        urgency = self.dynamic_return_urgency(game_state)
        home_weight = -(4 + 3 * urgency)
        weights = {
            'successor_score': 150,
            'distance_to_food': -2.2,
            'distance_to_home': home_weight,
            'carry_value': -2,
            'return_urgency': -3,
            'be_pacman': 8,
            'opening_mode': 0,
            'tiebreak_push': 0,
            'comeback_mode': 0,
            'deposit_food': 160,
            'enemy_distance': 2,
            'danger': -120,
            'capsule_distance': -4,
            'stop': -100,
            'reverse': -4,
        }
        if self.is_opening_phase(game_state):
            # Anti-rush opening: avoid over-committing too deep too early.
            weights['distance_to_home'] = min(weights['distance_to_home'], -12)
            weights['be_pacman'] = 4
            weights['opening_mode'] = 8
        if self.is_comeback_mode(game_state):
            weights['distance_to_food'] = -3.2
            weights['be_pacman'] = 18
            weights['comeback_mode'] = 25
            weights['distance_to_home'] = max(weights['distance_to_home'], -10)
        if self.is_tiebreak_push_mode(game_state):
            # Late tie-break push: force active scoring attempts.
            weights['successor_score'] = 240
            weights['distance_to_food'] = -4.5
            weights['be_pacman'] = 24
            weights['tiebreak_push'] = 40
            weights['distance_to_home'] = max(weights['distance_to_home'], -8)
        if self.should_return_home(game_state):
            weights['distance_to_home'] = min(-35, home_weight)
            weights['distance_to_food'] = 0
            weights['be_pacman'] = 0
        return weights


class DefensiveReflexAgent(ReflexCaptureAgent):
    """Patrolling defense that intercepts visible invaders and food losses."""

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        defending = self.get_food_you_are_defending(game_state).as_list()
        self.previous_defending_food = set(defending)
        self.missing_food_target = None

    def get_patrol_targets(self, game_state):
        targets = self.get_home_positions(game_state)
        if not targets:
            return [self.start] if self.start is not None else []

        by_y = {}
        for pos in targets:
            by_y.setdefault(pos[1], pos)

        y_values = sorted(by_y)
        if len(y_values) <= 3:
            selected = [by_y[y] for y in y_values]
        else:
            selected = [by_y[y_values[len(y_values) // 4]],
                        by_y[y_values[len(y_values) // 2]],
                        by_y[y_values[3 * len(y_values) // 4]]]

        unique = []
        for pos in selected:
            if pos not in unique:
                unique.append(pos)
        return unique

    def choose_action(self, game_state):
        my_pos = game_state.get_agent_position(self.index)
        current = set(self.get_food_you_are_defending(game_state).as_list())
        lost = self.previous_defending_food - current
        if lost:
            self.missing_food_target = min(lost,
                key=lambda pos: self.get_maze_distance(
                    my_pos, pos
                ) if my_pos is not None else 0
            )
        if self.missing_food_target is not None and my_pos is not None:
            try:
                if self.get_maze_distance(my_pos, self.missing_food_target) <= 1:
                    self.missing_food_target = None
            except Exception:
                self.missing_food_target = None
        self.previous_defending_food = current
        return super().choose_action(game_state)

    def should_raid(self, game_state):
        if self.is_lockdown_mode(game_state):
            return False

        if self.is_opening_phase(game_state):
            return False

        my_state = game_state.get_agent_state(self.index)
        if my_state.scared_timer > 0:
            return False

        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        visible_invaders = [e for e in enemies if e.is_pacman and e.get_position() is not None]
        if visible_invaders:
            return False

        # Attack to break ties or recover when behind.
        if self.is_comeback_mode(game_state) or self.is_tiebreak_push_mode(game_state):
            return True
        return self.get_score(game_state) < 0

    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)

        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()

        features['on_home'] = 1
        if my_state.is_pacman:
            features['on_home'] = 0

        invaders = []
        enemies = [successor.get_agent_state(i) for i in self.get_opponents(successor)]
        for enemy in enemies:
            if enemy.is_pacman and enemy.get_position() is not None:
                invaders.append(enemy)

        features['num_invaders'] = len(invaders)
        if invaders and my_pos is not None:
            distances = []
            for invader in invaders:
                try:
                    distances.append(self.fast_distance(my_pos, invader.get_position()))
                except Exception:
                    pass
            if distances:
                features['invader_distance'] = min(distances)

        raid_mode = self.should_raid(game_state)
        features['raid_mode'] = 1 if raid_mode else 0
        if raid_mode and my_pos is not None:
            food_list = self.get_food(successor).as_list()
            if food_list:
                features['distance_to_attack_food'] = self.nearest_distance(my_pos, food_list)

            carrying = getattr(my_state, 'num_carrying', 0)
            if my_state.is_pacman and carrying >= 2:
                features['distance_to_home'] = self.nearest_distance(
                    my_pos, self.get_home_positions(successor)
                )
                features['carry_value'] = carrying
            else:
                features['distance_to_home'] = 0
                features['carry_value'] = 0

        targets = []
        if self.missing_food_target is not None:
            targets = [self.missing_food_target]
        if not targets:
            patrol_targets = self.get_patrol_targets(successor)
            if patrol_targets:
                phase = (len(self.observation_history) // 30 + self.index) % len(patrol_targets)
                targets = [patrol_targets[phase]]

        if not invaders and not targets:
            # Entry-lane interception: occupy exits of dead-end corridors on our side.
            exits = self.get_home_side_dead_end_exits(successor)
            if exits:
                targets = exits

        if targets and my_pos is not None:
            features['patrol_distance'] = self.nearest_distance(my_pos, targets)

        if action == Directions.STOP:
            features['stop'] = 1
        reverse = Directions.REVERSE[
            game_state.get_agent_state(self.index).configuration.direction
        ]
        if action == reverse:
            features['reverse'] = 1

        return features

    def get_weights(self, game_state, action):
        weights = {
            'num_invaders': -500,
            'on_home': 100,
            'invader_distance': -20,
            'patrol_distance': -2,
            'raid_mode': 20,
            'distance_to_attack_food': -1.8,
            'distance_to_home': -20,
            'carry_value': -6,
            'stop': -100,
            'reverse': -4,
        }
        if self.is_comeback_mode(game_state):
            weights['raid_mode'] = 45
            weights['distance_to_attack_food'] = -2.6
            weights['carry_value'] = -10
        if not self.should_raid(game_state):
            weights['raid_mode'] = 0
            weights['distance_to_attack_food'] = 0
            weights['distance_to_home'] = 0
            weights['carry_value'] = 0
        return weights
