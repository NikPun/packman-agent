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

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None

    def register_initial_state(self, game_state):
        self.start = game_state.get_agent_position(self.index)
        CaptureAgent.register_initial_state(self, game_state)

    def choose_action(self, game_state):
        actions = game_state.get_legal_actions(self.index)
        if not actions:
            return Directions.STOP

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

        priority = {
            Directions.NORTH: 0,
            Directions.EAST: 1,
            Directions.SOUTH: 2,
            Directions.WEST: 3,
            Directions.STOP: 4,
        }
        return min(best_actions, key=lambda action: priority.get(action, 99))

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

    def should_return_home(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        carrying = getattr(my_state, 'num_carrying', 0)

        if not my_state.is_pacman:
            return False

        if carrying >= 5:
            return True

        if len(self.get_food(game_state).as_list()) <= 2:
            return True

        my_pos = my_state.get_position()
        if my_pos is None:
            return False

        for enemy_index in self.get_opponents(game_state):
            enemy = game_state.get_agent_state(enemy_index)
            enemy_pos = enemy.get_position()
            if (enemy_pos is not None and not enemy.is_pacman
                    and enemy.scared_timer <= 0):
                try:
                    if self.get_maze_distance(my_pos, enemy_pos) <= 2:
                        return True
                except Exception:
                    pass
        return False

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
        else:
            features['distance_to_home'] = 0
            features['carry_value'] = 0

        features['be_pacman'] = 1 if my_state.is_pacman else 0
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
                    enemy_distances.append(self.get_maze_distance(my_pos, enemy_pos))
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
        weights = {
            'successor_score': 150,
            'distance_to_food': -2.2,
            'distance_to_home': -1,
            'carry_value': -2,
            'be_pacman': 8,
            'deposit_food': 160,
            'enemy_distance': 2,
            'danger': -120,
            'capsule_distance': -4,
            'stop': -100,
            'reverse': -4,
        }
        if self.should_return_home(game_state):
            weights['distance_to_home'] = -35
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
        my_state = game_state.get_agent_state(self.index)
        if my_state.scared_timer > 0:
            return False

        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        visible_invaders = [e for e in enemies if e.is_pacman and e.get_position() is not None]
        if visible_invaders:
            return False

        # Attack to break ties or recover when behind.
        return self.get_score(game_state) <= 0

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
                    distances.append(self.get_maze_distance(my_pos, invader.get_position()))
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
        if not self.should_raid(game_state):
            weights['raid_mode'] = 0
            weights['distance_to_attack_food'] = 0
            weights['distance_to_home'] = 0
            weights['carry_value'] = 0
        return weights
