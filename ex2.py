import ext_plant
import heapq
import math

id = ["214453821"]


class Controller:
    def __init__(self, game: ext_plant.Game):
        self.game = game
        self.problem = game.get_problem()
        self.goal_reward = self.problem.get("goal_reward", 0)
        self.rows, self.cols = self.problem["Size"]
        self.walls = set(self.problem.get("Walls", []))
        self.max_steps = self.problem["horizon"]
        self.robot_probs = self.problem["robot_chosen_action_prob"]
        self.capacities = game.get_capacities()
        self.rewards_map = self.problem.get("plants_reward", {})

        self.avg_rewards = {}
        for pos, rew_list in self.rewards_map.items():
            self.avg_rewards[pos] = sum(rew_list) / len(rew_list) if rew_list else 0

        self.taps_pos = list(self.problem.get("Taps", {}).keys())
        self.golden_strategy = None

    def _heuristic(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _astar_distance(self, start, end, obstacles):
        pq = [(self._heuristic(start, end), 0, start, None)]
        visited = {start: 0}

        while pq:
            _, cost, curr, first_step = heapq.heappop(pq)
            if curr == end:
                return cost, first_step

            moves = [("UP", -1, 0), ("DOWN", 1, 0), ("LEFT", 0, -1), ("RIGHT", 0, 1)]
            for m_name, dr, dc in moves:
                nr, nc = curr[0] + dr, curr[1] + dc
                n_pos = (nr, nc)

                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    if n_pos not in self.walls and n_pos not in obstacles:
                        new_cost = cost + 1
                        if n_pos not in visited or new_cost < visited[n_pos]:
                            visited[n_pos] = new_cost
                            next_first = first_step if first_step else m_name
                            priority = new_cost + self._heuristic(n_pos, end)
                            heapq.heappush(pq, (priority, new_cost, n_pos, next_first))

        return float('inf'), None

    def _find_golden_strategy(self, robots_list, plants_dict, taps_dict, remaining_steps):
        best_ratio = -float('inf')
        best_strat = None
        initial_positions = {r[1] for r in robots_list}

        for rid, rpos, load in robots_list:
            if self.robot_probs[rid] < max(self.robot_probs.values()) * 0.75: continue

            obstacles = initial_positions - {rpos}
            possible_taps = taps_dict.keys() if load < self.capacities[rid] else [rpos]
            if load > 0 and len(taps_dict) == 0:
                possible_taps = [rpos]

            for t_pos in possible_taps:
                dist_to_tap = 0
                if t_pos != rpos:
                    d, _ = self._astar_distance(rpos, t_pos, obstacles)
                    if d == float('inf'): continue
                    dist_to_tap = d

                cost_load = 1 if (t_pos in taps_dict and load < self.capacities[rid]) else 0

                for p_pos in plants_dict.keys():
                    p_reward = self.avg_rewards.get(p_pos, 0)

                    d_tap_plant, _ = self._astar_distance(t_pos, p_pos, obstacles)
                    if d_tap_plant == float('inf'): continue

                    cost_pour = 1
                    cost_reset = 1
                    total_steps = (dist_to_tap + cost_load + d_tap_plant + cost_pour) / self.robot_probs[rid]
                    cycle_steps = total_steps + cost_reset

                    if total_steps > remaining_steps: continue
                    ratio = p_reward / cycle_steps

                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_strat = {
                            'rid': rid, 'tap': t_pos, 'plant': p_pos,
                            'base_reward': p_reward, 'base_steps': total_steps
                        }
        return best_strat

    def _estimate_global_strategy(self, robots_list, plants_dict, taps_dict, remaining_steps):
        sim_plants = plants_dict.copy()
        sim_robots = {r[0]: {'pos': r[1], 'load': r[2]} for r in robots_list}
        total_steps = 0
        total_reward = 0
        while sim_plants:
            all_positions = {data['pos'] for data in sim_robots.values()}
            best_step_cost = float('inf')
            best_reward = -float('inf')
            best_action = None

            for rid, r_data in sim_robots.items():
                if self.robot_probs[rid] < max(self.robot_probs.values()) * 0.75: continue
                rpos = r_data['pos']
                load = r_data['load']
                cap = self.capacities[rid]
                prob = self.robot_probs[rid]
                obstacles = all_positions - {rpos}
                for p_pos in list(sim_plants):
                    p_need = sim_plants[p_pos]
                    p_avg = self.avg_rewards.get(p_pos, 0)

                    if load > 0:
                        possible_pours = min(p_need, load)
                        cost_to_tap = 0
                        cost_loads = 0
                        tap_pos = rpos
                    else:
                        min_dist_tap = float('inf')
                        best_tap = None
                        for t_pos in taps_dict:
                            dist_tap, _ = self._astar_distance(rpos, t_pos, obstacles)
                            if dist_tap < min_dist_tap:
                                min_dist_tap = dist_tap
                                best_tap = t_pos
                        if best_tap is None: continue

                        d, _ = self._astar_distance(rpos, best_tap, obstacles)
                        cost_to_tap = d / prob
                        expected_loads_needed = math.ceil(p_need / prob)
                        possible_pours = min(p_need, expected_loads_needed, cap)
                        cost_loads = math.ceil(possible_pours / prob)
                        tap_pos = best_tap

                    dist_to_plant = self._heuristic(tap_pos, p_pos) / prob
                    cost_pours = math.ceil(possible_pours / prob)
                    current_cost = cost_to_tap + cost_loads + dist_to_plant + cost_pours
                    reward_gain = p_avg * possible_pours

                    if current_cost > remaining_steps: continue

                    current_ratio = reward_gain / current_cost if current_cost > 0 else -float('inf')
                    best_curr_ratio = best_reward / best_step_cost if best_action else -float('inf')

                    if current_cost > 0 and current_ratio > best_curr_ratio:
                        best_step_cost = current_cost
                        best_reward = reward_gain
                        best_action = (rid, tap_pos, p_pos, possible_pours, current_cost, reward_gain)

            if best_action is None:
                return -1

            rid, tap_pos, p_pos, pours, cost, rew = best_action
            total_steps += cost
            total_reward += rew
            sim_robots[rid]['pos'] = p_pos
            sim_robots[rid]['load'] = sim_robots[rid]['load'] - pours if sim_robots[rid]['load'] >= pours else 0
            sim_plants[p_pos] -= pours
            if sim_plants[p_pos] <= 0:
                del sim_plants[p_pos]

        total_reward += self.goal_reward

        avg_rew_val = 0
        if self.avg_rewards:
            avg_rew_val = sum(self.avg_rewards.values()) / len(self.avg_rewards)

        if total_steps == 0: return 0
        return (self.goal_reward + avg_rew_val) / total_steps

    def _find_best_continuation_global(self, robots_list, plants_dict, taps_dict, remaining_steps):
        best_ratio = -float('inf')
        best_strat = None
        all_positions = {r[1] for r in robots_list}

        for rid, rpos, load in robots_list:
            if self.robot_probs[rid] < max(self.robot_probs.values()) * 0.75: continue
            obstacles = all_positions - {rpos}
            possible_taps = taps_dict.keys() if load < self.capacities[rid] else [rpos]
            if load > 0 and len(taps_dict) == 0:
                possible_taps = [rpos]

            for t_pos in possible_taps:
                dist_to_tap = 0
                if t_pos != rpos:
                    d, _ = self._astar_distance(rpos, t_pos, obstacles)
                    if d == float('inf'): continue
                    dist_to_tap = d

                cost_load = 1 if (t_pos in taps_dict and load < self.capacities[rid]) else 0

                for p_pos in plants_dict.keys():
                    p_reward = self.avg_rewards.get(p_pos, 0)

                    d_tap_plant, _ = self._astar_distance(t_pos, p_pos, obstacles)
                    if d_tap_plant == float('inf'): continue

                    cost_pour = 1
                    total_steps = (dist_to_tap + cost_load + d_tap_plant + cost_pour) / self.robot_probs[rid]

                    if total_steps <= 0.001: continue
                    if total_steps > remaining_steps: continue
                    ratio = p_reward / total_steps

                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_strat = {
                            'rid': rid, 'tap': t_pos, 'plant': p_pos,
                            'base_reward': p_reward, 'base_steps': total_steps
                        }
        return best_strat, best_ratio

    def choose_next_action(self, state):
        robots_t, plants_t, taps_t, total_need = state
        robots_list = sorted([r for r in robots_t], key=lambda x: x[0])
        plants_dict = dict(plants_t)
        taps_dict = dict(taps_t)
        current_step = self.game.get_current_steps()
        remaining_steps = self.max_steps - current_step
        if remaining_steps <= 0: return "RESET"

        if self.golden_strategy is None:
            golden_strat = self._find_golden_strategy(robots_list, plants_dict, taps_dict, remaining_steps)
            if golden_strat is None: return "RESET"

            global_ratio = self._estimate_global_strategy(robots_list, plants_dict, taps_dict, remaining_steps)
            golden_reward = golden_strat['base_reward']
            golden_steps = golden_strat['base_steps']
            golden_efficiency = golden_reward / (golden_steps + 1)

            if global_ratio > golden_efficiency:
                self.strategy_mode = 'GLOBAL'
                self.golden_strategy = self._find_next_greedy_task(robots_list, plants_dict, taps_dict, remaining_steps)
            else:
                self.strategy_mode = 'GOLDEN'
                self.golden_strategy = golden_strat

            if not self.golden_strategy: return "RESET"

        target_rid = self.golden_strategy['rid']
        target_tap = self.golden_strategy['tap']
        target_plant = self.golden_strategy['plant']

        curr_robot = next((r for r in robots_t if r[0] == target_rid), None)
        if not curr_robot: return "RESET"

        rpos = curr_robot[1]
        load = curr_robot[2]
        all_positions = {r[1] for r in robots_t}
        obstacles = all_positions - {rpos}

        if rpos == target_plant and (load == 0 or target_plant not in plants_dict):
            if self.strategy_mode == 'GLOBAL':
                current_plants = plants_dict.copy()
                if not current_plants: return "RESET"
                next_task = self._find_next_greedy_task(robots_list, current_plants, taps_dict, remaining_steps)
                if next_task:
                    self.golden_strategy = next_task
                    target_rid = next_task['rid']
                    target_tap = next_task['tap']
                    target_plant = next_task['plant']
                    curr_robot = next((r for r in robots_t if r[0] == target_rid), None)
                    rpos = curr_robot[1]
                    load = curr_robot[2]
                    obstacles = all_positions - {rpos}
                else:
                    return "RESET"
            else:
                golden_reward = self.golden_strategy['base_reward']
                golden_steps = self.golden_strategy['base_steps']
                reset_efficiency = golden_reward / (golden_steps + 1)
                current_plants = plants_dict.copy()
                cont_strat, cont_efficiency = self._find_best_continuation_global(robots_list, current_plants,
                                                                                  taps_dict, remaining_steps)

                if cont_strat and cont_efficiency > reset_efficiency:
                    self.golden_strategy = cont_strat
                    target_rid = cont_strat['rid']
                    target_tap = cont_strat['tap']
                    target_plant = cont_strat['plant']
                    curr_robot = next((r for r in robots_t if r[0] == target_rid), None)
                    rpos = curr_robot[1]
                    load = curr_robot[2]
                    obstacles = all_positions - {rpos}
                elif self.strategy_mode == 'GOLDEN':
                    return "RESET"

        prob = self.robot_probs[target_rid]
        plant_need = plants_dict.get(target_plant, 0)
        expected_water_needed = math.ceil(plant_need / prob)
        target_water_level = min(self.capacities[target_rid], expected_water_needed)
        if not taps_dict: target_water_level = 0
        needs_water = (load < target_water_level)

        if rpos == target_plant and load == 0:
            needs_water = True

        if needs_water and (rpos != target_plant or load == 0):
            if target_tap not in taps_dict:
                self.golden_strategy = None
                return "RESET"

            if rpos == target_tap:
                return f"LOAD ({target_rid})"

            _, move = self._astar_distance(rpos, target_tap, obstacles)
            if move: return f"{move} ({target_rid})"
        else:
            if rpos == target_plant:
                if load > 0 and target_plant in plants_dict:
                    return f"POUR ({target_rid})"
                else:
                    return "RESET"
            _, move = self._astar_distance(rpos, target_plant, obstacles)
            if move: return f"{move} ({target_rid})"

        return "RESET"

    def _find_next_greedy_task(self, robots_list, plants_dict, taps_dict, remaining_steps):
        best_score = -float('inf')
        best_task = None
        all_positions = {r[1] for r in robots_list}

        for rid, rpos, load in robots_list:
            if self.robot_probs[rid] < max(self.robot_probs.values()) * 0.75: continue
            obstacles = all_positions - {rpos}
            possible_taps = taps_dict.keys() if load < self.capacities[rid] else [rpos]
            if len(taps_dict) == 0 and load > 0: possible_taps = [rpos]

            for t_pos in possible_taps:
                dist_to_tap = 0
                if t_pos != rpos:
                    d, _ = self._astar_distance(rpos, t_pos, obstacles)
                    if d == float('inf'): continue
                    dist_to_tap = d

                cost_load = 1 if (t_pos in taps_dict and load < self.capacities[rid]) else 0

                for p_pos, p_need in plants_dict.items():
                    d_tap_plant, _ = self._astar_distance(t_pos, p_pos, obstacles)
                    if d_tap_plant == float('inf'): continue

                    total_steps = dist_to_tap + cost_load + d_tap_plant + 1

                    p_avg = self.avg_rewards.get(p_pos, 0)

                    score = (p_avg * p_need) / total_steps if total_steps > 0 else -float('inf')
                    expected_steps = total_steps / self.robot_probs[rid]

                    if expected_steps > remaining_steps: continue
                    if score > best_score:
                        best_score = score
                        best_task = {'rid': rid, 'tap': t_pos, 'plant': p_pos,
                                     'base_reward': best_score, 'base_steps': expected_steps}
        return best_task