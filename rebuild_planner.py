"""Plan and simulate the railway rebuilding minigame from explicit game data."""

import argparse
import json
import random
import sys
from collections import Counter
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from itertools import combinations_with_replacement
from math import comb, factorial, prod
from pathlib import Path


MUST_MOVE = -1
CAN_COLLECT = 0


@dataclass(frozen=True)
class Site:
    name: str
    resource: int
    base: int
    blocked: bool = False


@dataclass(frozen=True)
class Task:
    requirements: tuple[int, ...]
    points: int
    repeat: bool
    observed: tuple[int, ...] = ()


@dataclass(frozen=True)
class Rules:
    resources: tuple[str, ...]
    sites: tuple[Site, ...]
    tasks: tuple[Task, ...]
    combo_bonus: tuple[int, ...]
    multipliers: dict[int, tuple[int, ...]]
    deck: tuple[int, ...]
    hand_size: int
    total_rounds: int
    target: int
    observed_score: int = 0
    lock_move_during_collection: bool = False
    finish_combo_before_move: bool = False
    draw_history: tuple[tuple[int, ...], ...] = ()
    refresh_tasks: bool = False
    unstable_map: bool = False
    exhaustion_history: tuple[tuple[bool, ...], ...] = ()


@dataclass(frozen=True)
class State:
    position: int
    totals: tuple[int, ...]
    hand: tuple[int, ...]
    collection: int = MUST_MOVE  # Or CAN_COLLECT, or the last card in the combo.


@dataclass(frozen=True)
class Action:
    kind: str
    card: int
    position: int
    gains: tuple[int, ...] = ()


@dataclass(frozen=True)
class Forecast:
    round: int
    mean_score: float
    score_range: tuple[int, int]
    target_probability: float
    scenarios: int
    historical_deals: int
    exhaustion_patterns: int = 1


@dataclass(frozen=True)
class Plan:
    end: State
    actions: tuple[Action, ...] = ()
    prediction: Forecast | None = None
    refresh_opportunities: int = 0


def read_game(path: Path) -> tuple[Rules, State, int]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    resources = tuple(data["resources"])
    if not resources or len(set(resources)) != len(resources):
        raise ValueError("resources 必须包含不重复的资源名")

    def amounts(values: dict[str, int], default: int = 0) -> tuple[int, ...]:
        if set(values).difference(resources) or any(
            type(value) is not int or value < 0 for value in values.values()
        ):
            raise ValueError("资源数量必须是非负整数，且资源名必须在 resources 中定义")
        return tuple(values.get(resource, default) for resource in resources)

    sites = tuple(
        Site(site["name"], resources.index(site["resource"]), site["base"], site.get("blocked", False))
        for site in data["sites"]
    )
    if not sites or any(type(site.base) is not int or site.base < 0 for site in sites):
        raise ValueError("sites 必须按顺时针列出地图，base 必须为非负整数")
    if any(type(site.blocked) is not bool for site in sites):
        raise ValueError("sites 的 blocked 必须为布尔值")
    tasks = tuple(
        Task(amounts(task["requirements"]), task["points"], task.get("repeat", False))
        for task in data["tasks"]
    )
    if not tasks or any(
        not any(task.requirements) or type(task.points) is not int or task.points <= 0
        for task in tasks
    ):
        raise ValueError("每个任务都需要至少一种资源，且重建值必须是正整数")

    deck = tuple(data["draw_points"])
    hand_size = data["hand_size"]
    total_rounds = data["total_rounds"]
    target = data["target"]
    if not deck or any(type(value) is not int or value <= 0 for value in deck):
        raise ValueError("draw_points 必须包含正整数点数")
    if any(type(value) is not int or value <= 0 for value in (hand_size, total_rounds, target)):
        raise ValueError("手牌张数、总回合数和达标重建值必须为正整数")
    history = data.get("draw_history", [])
    if not isinstance(history, list) or any(
        not isinstance(hand, list) or len(hand) != hand_size
        or any(type(card) is not int or card not in deck for card in hand)
        for hand in history
    ):
        raise ValueError("draw_history 只能包含与发牌张数及点数范围一致的完整手牌")
    rules = Rules(
        resources, sites, tasks, amounts(data["combo_bonus"]),
        {int(turn): amounts(values, 1) for turn, values in data.get("multipliers", {}).items()},
        deck, hand_size, total_rounds, target,
        draw_history=tuple(tuple(sorted(hand)) for hand in history),
    )

    start = data["start"]
    turn = start["round"]
    position = start["position"]
    hand = tuple(start["hand"])
    collection = start.get("collection", MUST_MOVE)
    if type(turn) is not int or not 1 <= turn <= rules.total_rounds:
        raise ValueError("start.round 超出总回合数")
    if type(position) is not int or not 0 <= position < len(rules.sites):
        raise ValueError("start.position 超出地图下标范围")
    if len(hand) > hand_size or any(type(card) is not int or card not in deck for card in hand):
        raise ValueError("start.hand 的牌数或点数超出配置范围")
    if type(collection) is not int or collection not in (MUST_MOVE, CAN_COLLECT, *deck):
        raise ValueError("start.collection 应为 -1、0 或上一次采集使用的点数")
    return rules, State(position, amounts(start.get("totals", {})), tuple(sorted(hand)), collection), turn


def evaluate(rules: Rules, totals: tuple[int, ...]) -> tuple[int, int, float]:
    score = rules.observed_score
    partial = 0.0
    for task in rules.tasks:
        progress = tuple(have + seen for have, seen in zip(totals, task.observed)) if task.observed else totals
        amounts = tuple((have, need) for have, need in zip(progress, task.requirements) if need)
        completions = min(have // need for have, need in amounts)
        if task.repeat:
            score += completions * task.points
        elif completions:
            score += task.points
            continue
        # Gathering one half of a two-resource task still helps, even if the
        # other half is at zero. Cap each bar once this copy can be completed.
        fractions = tuple(min(1, have / need - completions) for have, need in amounts)
        partial += (0.75 * min(fractions) + 0.25 * sum(fractions) / len(fractions)) * task.points
    return int(score >= rules.target), score, partial


def card_actions(sites, combo_bonus, factors, position, hand, collection,
                 lock_move, finish_combo):
    site = sites[position]
    combo_available = not site.blocked and collection > 0 and collection + 1 in hand
    can_move = collection <= 0 or (
        not lock_move and not (finish_combo and combo_available)
    )
    for card in dict.fromkeys(hand):
        index = hand.index(card)
        remaining = hand[:index] + hand[index + 1:]
        if can_move:
            destination = (position + card) % len(sites)
            yield remaining, CAN_COLLECT, Action("move", card, destination)

        chained = collection > 0 and card == collection + 1
        if site.blocked or (collection != CAN_COLLECT and not chained):
            continue
        gains = list(combo_bonus) if chained else [0] * len(combo_bonus)
        gains[site.resource] += site.base * card * factors[site.resource]
        yield remaining, card, Action("combo" if chained else "collect", card, position, tuple(gains))


def options(rules: Rules, state: State, factors: tuple[int, ...]):
    for remaining, collection, action in card_actions(
        rules.sites, rules.combo_bonus, factors, state.position, state.hand,
        state.collection, rules.lock_move_during_collection, rules.finish_combo_before_move,
    ):
        totals = (tuple(have + gain for have, gain in zip(state.totals, action.gains))
                  if action.gains else state.totals)
        yield State(action.position, totals, remaining, collection), action


def round_outcomes(rules: Rules, start: State, turn: int):
    factors = rules.multipliers.get(turn, (1,) * len(rules.resources))
    needs = tuple(
        tuple((index, max(0, need - seen)) for index, (need, seen) in enumerate(
            zip(task.requirements, task.observed or (0,) * len(start.totals))) if need)
        for task in rules.tasks if rules.refresh_tasks and not task.repeat
    )

    @cache
    def completed(totals):
        return sum(all(totals[index] >= need for index, need in task) for task in needs)

    starting = completed(start.totals)
    pending = {start: Plan(start)}
    endings = {}
    # Each action consumes one card. Finish the entire layer before expanding
    # equivalent states, so a route that unlocked a new task sooner survives.
    while pending:
        following_plans = {}
        for plan in pending.values():
            ending = (plan.end.position, plan.end.totals)
            existing = endings.get(ending)
            if existing is None or plan.refresh_opportunities > existing.refresh_opportunities:
                endings[ending] = plan
            for following, action in options(rules, plan.end, factors):
                opportunities = plan.refresh_opportunities
                if needs and any(action.gains):
                    opportunities += completed(plan.end.totals) - starting
                existing = following_plans.get(following)
                if existing is None or opportunities > existing.refresh_opportunities:
                    following_plans[following] = Plan(
                        following, (*plan.actions, action), refresh_opportunities=opportunities,
                    )
        pending = following_plans
    yield from endings.values()


def draw(rules: Rules, rng: random.Random) -> tuple[int, ...]:
    return tuple(sorted(rng.choices(rules.deck, k=rules.hand_size)))


def next_round(state: State, hand: tuple[int, ...]) -> State:
    return replace(state, hand=hand, collection=MUST_MOVE)


def prediction_weights(deck, history):
    configured = Counter(deck)
    if not history:
        return configured
    observed = Counter(card for hand in history for card in hand)
    # Shrink toward the configured distribution using a 50-card prior.
    return Counter({card: 50 * count + len(deck) * observed[card]
                    for card, count in configured.items()})


def draw_scenarios(rules: Rules, rng: random.Random, samples: int):
    history = tuple(hand for hand in rules.draw_history if len(hand) == rules.hand_size)
    counts = prediction_weights(rules.deck, history)
    support = comb(len(counts) + rules.hand_size - 1, rules.hand_size)
    if support > max(512, samples):
        cards, weights = zip(*counts.items())
        hands = (tuple(sorted(rng.choices(cards, weights, k=rules.hand_size))) for _ in range(samples))
        return tuple(Counter(hands).items())

    hand_weight = factorial(rules.hand_size)
    distribution = []
    for hand in combinations_with_replacement(sorted(counts), rules.hand_size):
        occurrences = Counter(hand)
        weight = hand_weight // prod(factorial(n) for n in occurrences.values())
        weight *= prod(counts[card] ** n for card, n in occurrences.items())
        distribution.append((hand, weight))
    if samples >= support:
        return tuple(distribution)

    # Shared, stratified draws reduce the noise in comparisons between plans.
    total_weight = sum(weight for _, weight in distribution)
    selected = Counter()
    index = 0
    upper = distribution[index][1]
    for sample in range(samples):
        point = (sample * total_weight + rng.randrange(total_weight)) // samples
        while point >= upper:
            index += 1
            upper += distribution[index][1]
        selected[distribution[index][0]] += 1
    return tuple(selected.items())


def resource_frontier(values, totals):
    """Remove outcomes that give no more of any resource at the same destination."""
    frontier = []
    for value in sorted(values, key=lambda item: sum(totals(item)), reverse=True):
        gains = totals(value)
        if not any(all(a >= b for a, b in zip(kept, gains)) for _, kept in frontier):
            frontier.append((value, gains))
    return [value for value, _ in frontier]


@lru_cache(maxsize=4)
def future_search(sites, combo_bonus, factors, lock_move, finish_combo):
    zero = (0,) * len(combo_bonus)

    @lru_cache(maxsize=24000)
    def gains_from(position, hand, collection):
        outcomes = {zero}
        for remaining, next_collection, action in card_actions(
            sites, combo_bonus, factors, position, hand, collection, lock_move, finish_combo,
        ):
            subsequent = gains_from(action.position, remaining, next_collection)
            if action.gains:
                outcomes.update(tuple(a + b for a, b in zip(action.gains, gains)) for gains in subsequent)
            else:
                outcomes.update(subsequent)
        # The forecast ends after this deal, so end position is immaterial.
        return tuple(resource_frontier(outcomes, lambda gains: gains))

    return gains_from


def exhaustion_scenarios(rules: Rules):
    current = tuple(site.blocked for site in rules.sites)
    # The interface has shown nodes reopening and other nodes exhausting at
    # the same phase change. Only replay masks seen on this board.
    alternative = next((mask for mask in reversed(rules.exhaustion_history)
                        if len(mask) == len(current) and mask != current), None)
    if alternative is None:
        return ((rules.sites, 1),)
    replay = tuple(replace(site, blocked=blocked)
                   for site, blocked in zip(rules.sites, alternative))
    return ((rules.sites, 2), (replay, 1))


def choose(rules: Rules, state: State, turn: int, rng: random.Random, samples: int, beam: int) -> Plan:
    last_turn = turn == rules.total_rounds

    @cache
    def value(totals: tuple[int, ...]):
        return evaluate(rules, totals)

    def current_rank(plan: Plan):
        reserve = sum(plan.end.totals) if not last_turn else 0
        # With no points or progress at stake, skip clicks and don't play
        # movement cards just to empty the hand.
        _, score, partial = value(plan.end.totals)
        return score, plan.refresh_opportunities, partial, reserve, -len(plan.actions)

    endings = list(round_outcomes(rules, state, turn))
    if last_turn or samples == 0 or not state.hand:
        return max(endings, key=current_rank)

    by_position = {}
    for plan in endings:
        by_position.setdefault(plan.end.position, []).append(plan)
    viable = [
        sorted(resource_frontier(plans, lambda plan: (*plan.end.totals, plan.refresh_opportunities)),
               key=current_rank, reverse=True)
        for plans in by_position.values()
    ]
    ranked = sorted((plan for group in viable for plan in group), key=current_rank, reverse=True)
    candidates = dict.fromkeys([*ranked[:beam], *(group[0] for group in viable)])
    for resource in range(len(rules.resources)):
        candidates[max(ranked, key=lambda plan: plan.end.totals[resource])] = None
    masks = exhaustion_scenarios(rules) if samples >= 2 else ((rules.sites, 1),)
    hands = draw_scenarios(rules, rng, max(1, samples // len(masks)))
    weight_sum = sum(weight for _, weight in hands) * sum(weight for _, weight in masks)
    future_factors = rules.multipliers.get(turn + 1, (1,) * len(rules.resources))
    searches = tuple(
        (future_search(sites, rules.combo_bonus, future_factors,
                       rules.lock_move_during_collection and not rules.refresh_tasks,
                       rules.finish_combo_before_move), weight)
        for sites, weight in masks
    )

    @cache
    def forecast(totals, position):
        passing = points = progress = 0
        scores = []
        for gains_from, mask_weight in searches:
            for hand, hand_weight in hands:
                best = max(
                    value(tuple(have + gain for have, gain in zip(totals, gains)))
                    for gains in gains_from(position, hand, MUST_MOVE)
                )
                weight = mask_weight * hand_weight
                passing += weight * best[0]
                points += weight * best[1]
                progress += weight * best[2]
                scores.append(best[1])
        return passing, points, progress, min(scores), max(scores)

    def forecast_position(plan):
        # A planned endpoint may not exist when the layout itself changes.
        return state.position if rules.unstable_map else plan.end.position

    def forecast_rank(plan: Plan):
        current_points, opportunities, *tie_breakers = current_rank(plan)
        _, points, progress, _, _ = forecast(plan.end.totals, forecast_position(plan))
        # Discount points that still depend on a new hand and unknown tasks.
        future_weight = 2 if rules.unstable_map else 3
        return (future_weight * points + weight_sum * current_points,
                current_points, opportunities, progress, *tie_breakers)

    best = max(candidates, key=forecast_rank)
    passing, points, _, low, high = forecast(best.end.totals, forecast_position(best))
    prediction = Forecast(turn + 1, points / weight_sum, (low, high), passing / weight_sum,
                          len(hands) * len(masks),
                          sum(len(hand) == rules.hand_size for hand in rules.draw_history), len(masks))
    return replace(best, prediction=prediction)


def explain_decision(rules: Rules, state: State, plan: Plan, turn: int) -> str:
    if not plan.actions:
        factors = rules.multipliers.get(turn, (1,) * len(rules.resources))
        if not state.hand:
            reason = "手牌已用完"
        elif not any(options(rules, state, factors)):
            reason = "剩余手牌无法执行合法动作"
        else:
            reason = "保留当前位置交给下一回合更合适" if plan.prediction is not None else "继续出牌无法改善当前方案"
        action = "结算本局" if turn == rules.total_rounds else "结束回合"
        return f"{action}。原因是{reason}。"

    first = plan.actions[0]
    resource = rules.resources[rules.sites[first.position].resource]
    if first.kind == "move":
        action = f"用 {first.card} 点牌前进到{resource}点"
    elif first.kind == "combo":
        action = f"同一地点采集已用 {state.collection} 点牌，接上 {first.card} 点牌触发 COMBO+"
    else:
        action = f"用 {first.card} 点牌收集{resource}"
    reasons = []
    if first.kind == "move" and state.collection == MUST_MOVE:
        reasons.append("本回合必须先前进才能采集")
    if first.kind == "move" and rules.sites[first.position].blocked:
        reasons.append("落点已耗尽，这一步用于经过该点")
    if first.gains:
        gains = "、".join(f"{name} +{gain}" for name, gain in zip(rules.resources, first.gains) if gain)
        if gains:
            reasons.append(f"这一步预计获得{gains}")
    before = evaluate(rules, state.totals)[1]
    after = evaluate(rules, plan.end.totals)[1]
    if after > before:
        reasons.append(f"按本回合路线预计增加 {after - before} 重建值，达到 {after}/{rules.target}")
    progress = []
    for task in rules.tasks:
        seen = task.observed or (0,) * len(rules.resources)
        for name, need, observed, start, end in zip(
            rules.resources, task.requirements, seen, state.totals, plan.end.totals
        ):
            old, new = observed + start, min(need, observed + end)
            if new > old:
                progress.append(f"{task.points} 分任务的{name} {old}→{new}/{need}")
    if progress:
        reasons.append("预计推进" + "、".join(dict.fromkeys(progress[:3])))
    if not progress and first.kind == "move" and plan.prediction is not None:
        reasons.append(f"下回合试算平均为 {plan.prediction.mean_score:.1f} 重建值")
    return f"{action}。" + "。".join(reasons) + "。" if reasons else f"{action}。这一步用于进入后续采集路线。"


def report(rules: Rules, state: State, plan: Plan, turn: int) -> dict:
    def resources(totals: tuple[int, ...]) -> dict[str, int]:
        return dict(zip(rules.resources, totals))

    actions = []
    for action in plan.actions:
        step = {
            "action": action.kind,
            "card": action.card,
            "position": action.position,
            "site": rules.sites[action.position].name,
        }
        if action.gains:
            step["gains"] = resources(action.gains)
        actions.append(step)
    actions.append({"action": "end_round"})
    reached, score, _ = evaluate(rules, plan.end.totals)
    result = {
        "round": turn,
        "hand": state.hand,
        "actions": actions,
        "end_position": plan.end.position,
        "end_totals": resources(plan.end.totals),
        "rebuild_value": score,
        "target_reached": bool(reached),
    }
    if plan.prediction is not None:
        prediction = plan.prediction
        result["next_round_forecast"] = {
            "round": prediction.round,
            "mean_score": round(prediction.mean_score, 2),
            "score_range": prediction.score_range,
            "target_probability": round(prediction.target_probability, 4),
            "scenarios": prediction.scenarios,
            "historical_deals": prediction.historical_deals,
            "exhaustion_patterns": prediction.exhaustion_patterns,
        }
    return result


def read_hand(rules: Rules, turn: int) -> tuple[int, ...]:
    while True:
        line = input(f"第 {turn} 回合，请输入 {rules.hand_size} 张新牌的点数（空格分隔）\n")
        try:
            hand = tuple(sorted(map(int, line.split())))
            if len(hand) == rules.hand_size and all(card in rules.deck for card in hand):
                return hand
        except ValueError:
            pass
        print(f"牌数须为 {rules.hand_size}，允许的点数为 {sorted(set(rules.deck))}。")


def task_signature(row):
    return row["points"], tuple(sorted((name, pair[1]) for name, pair in row["progress"].items()))


def revealed_tasks(previous, current):
    """A checked-off resource can disappear without replacing its task."""
    before_score, _, before_rows, _ = previous
    score, _, rows, _ = current
    if len(rows) != len(before_rows):
        known = {task_signature(row) for row in before_rows}
        return [row for row in rows if task_signature(row) not in known and not any(
            row["points"] == old["points"]
            and set(task_signature(row)[1]) <= set(task_signature(old)[1])
            for old in before_rows)]
    revealed = []
    for old, new in zip(before_rows, rows):
        old_points, old_needs = task_signature(old)
        new_points, new_needs = task_signature(new)
        same_task = old_points == new_points and set(new_needs) <= set(old_needs)
        reset = same_task and score > before_score and any(
            done < old["progress"][name][0] for name, (done, _) in new["progress"].items()
        )
        if not same_task or reset:
            revealed.append(new)
    return revealed


def tasks_in_motion(previous, current, gains):
    """A spent card can disappear before counters and task icons finish updating."""
    before_score, before_target, before_rows, _ = previous
    score, target, rows, _ = current
    if target != before_target:
        return False
    if score != before_score:
        return score < before_score or len(rows) < len(before_rows) or not revealed_tasks(previous, current)
    if len(rows) != len(before_rows):
        return True
    for before, after in zip(before_rows, rows):
        old, new = before["progress"], after["progress"]
        if before["points"] != after["points"] or not new.keys() <= old.keys():
            return True
        for resource, (done, limit) in old.items():
            expected = min(limit, done + gains.get(resource, 0))
            if resource not in new:
                if expected < limit:
                    return True
                continue  # A completed requirement may become a checkmark.
            now, goal = new[resource]
            if goal != limit or now < expected:
                return True
        if all(done >= limit for done, limit in new.values()):
            return True
    return False


def keep_visible_tasks(previous, current):
    """Keep a recently visible requirement when only its icon flickers out."""
    before_score, before_target, before_rows, _ = previous
    score, target, rows, base = current
    if target == before_target and score < before_score:
        return before_score, before_target, before_rows, base
    if (score, target) != (before_score, before_target) or len(rows) != len(before_rows):
        return current
    restored = []
    for before, after in zip(before_rows, rows):
        old, new = before["progress"], after["progress"]
        if (before["points"] == after["points"] and new.keys() <= old.keys()
                and all(limit == old[name][1] for name, (_, limit) in new.items())):
            progress = {**old, **new}
            for name, (done, limit) in new.items():
                progress[name] = (max(old[name][0], done), limit)
            restored.append({"progress": progress, "points": after["points"]})
        else:
            restored.append(after)
    return score, target, restored, base


def run_vision(args, configured, state, game=None):
    from PIL import Image
    from rebuild_vision import (
        GatherUnavailable, MoveUnavailable, RecognitionError, Vision, confirm_discard_prompt, deal_next,
        dismiss_stage_rules, end_round, execute_round, same_layout, same_map, wait_for,
    )
    from statistics import median_low
    import time

    vision = Vision()
    resumed_after_discard = False
    if args.screenshot:
        with Image.open(args.screenshot) as image:
            frame = vision.read(image)
    else:
        print("正在读取游戏窗口。按 F12 可停止。", flush=True)
        if args.auto:
            image = game.screenshot()
            viewport = next(vision.viewports(image))
            pixels = dismiss_stage_rules(game, vision, viewport, viewport.pixels(image))
            selected = vision.selection(pixels)
            if vision.discard_prompt(pixels):
                confirm_discard_prompt(game, vision, viewport)
                resumed_after_discard = True
            elif selected:
                game.click(viewport.target(selected))
            time.sleep(0.5)
        frame = wait_for(game, vision, lambda new: new.settled_cards and (
                         bool(new.cards) or (args.auto and not resumed_after_discard and bool(vision.read_round(new)))),
                         "未读到完整手牌，请在发牌后、选牌前启动", skip_stage_rules=args.auto)

    if not frame.hand and not args.auto:
        raise RecognitionError("未读到有效手牌")
    # On resume the visible cards may be leftovers from an earlier deal.
    # Once a new deal is confirmed below, its observed size takes over.
    dealt_size = max(len(frame.hand), configured.hand_size)
    observed_deals = []
    collection = args.resume_collection if args.auto else state.collection
    if resumed_after_discard:
        collection = MUST_MOVE
    elif args.auto and collection == MUST_MOVE:
        badge_slots = vision.combo_slots(frame.pixels, frame.cards)
        eligible = {card.value for card in frame.cards if card.value > 1
                    and any(abs(card.center[0] - slot) <= 14 for slot in badge_slots)}
        if len(eligible) == 1:
            collection = eligible.pop() - 1
            print("【日志】已从手牌上的 COMBO+ 恢复连用状态。", flush=True)
    fallback = {
        name: median_low(site.base for site in configured.sites if site.resource == index)
        for index, name in enumerate(configured.resources)
        if any(site.resource == index for site in configured.sites)
    }
    known_bases = {}
    previous_hud = None
    pending_gains = {}
    previous_map = None
    unstable_map = False
    exhaustion_history = []

    if args.auto:
        frame = wait_for(game, vision, lambda new: bool(vision.read_round(new)),
                         "无法读取开始回合")
    current, total_rounds = vision.read_round(frame)
    followup_move_blocked = False
    while True:
        try:
            hud = vision.read_hud(frame)
        except RecognitionError:
            if not args.auto:
                raise

            def ready_hud(new):
                nonlocal hud
                if (new.position != frame.position or new.hand != frame.hand
                        or not new.settled_cards or not same_map(frame, new)):
                    return False
                hud = vision.read_hud(new)
                return True

            frame = wait_for(game, vision, ready_hud, "无法读取稳定的任务进度", timeout=4, stable=False)

        detected_hud = hud
        if previous_hud and (
            tasks_in_motion(previous_hud, hud, pending_gains)
            or hud[0] != previous_hud[0] or revealed_tasks(previous_hud, hud)
        ):
            last_read = None
            stable_read = None

            def updated_hud(new):
                nonlocal hud, detected_hud, last_read, stable_read
                if (new.position != frame.position or new.hand != frame.hand
                        or not new.settled_cards or not same_map(frame, new)):
                    return False
                candidate = vision.read_hud(new)
                if last_read is None or candidate[:3] != last_read[:3]:
                    last_read = candidate
                    return False
                if candidate[0] >= previous_hud[0] and candidate[1] == previous_hud[1]:
                    stable_read = candidate
                if tasks_in_motion(previous_hud, candidate, pending_gains):
                    return False
                hud = candidate
                detected_hud = candidate
                return True

            try:
                frame = wait_for(game, vision, updated_hud, "等待同回合任务栏更新", timeout=2.5, stable=False)
            except RecognitionError:
                if stable_read is not None:
                    hud = detected_hud = stable_read
                if hud[0] > previous_hud[0] and stable_read is None:
                    raise RecognitionError("重建值已增加，但任务栏读数尚未稳定")
                hud = keep_visible_tasks(previous_hud, hud)

        score, target, rows, current_base = hud
        new_tasks = revealed_tasks(previous_hud, hud) if previous_hud else []
        previous_hud = hud
        pending_gains = {}
        map_layout = tuple(node.resource for node in frame.nodes)
        if previous_map is not None and not same_layout(previous_map, frame):
            known_bases.clear()
            exhaustion_history.clear()
            unstable_map = True
        exhausted = tuple(node.blocked for node in frame.nodes)
        if not exhaustion_history or exhausted != exhaustion_history[-1]:
            previous = exhaustion_history[-1] if exhaustion_history else ()
            exhaustion_history = [*exhaustion_history[-3:], exhausted]
            if args.auto and (any(exhausted) or any(previous)):
                blocked_names = "、".join(f"{i}号{node.resource}点" for i, node in enumerate(frame.nodes)
                                         if node.blocked)
                print(f"【日志】当前耗尽的资源点：{blocked_names or '无'}。按画面更新采集路线。", flush=True)
        if current_base is not None and current_base > 0:
            if known_bases.get(frame.position, current_base) != current_base:
                known_bases.clear()
                unstable_map = True
            known_bases[frame.position] = current_base
        previous_map = frame
        map_base = median_low(known_bases.values()) if known_bases else None
        resource_bases = {}
        for index, base in known_bases.items():
            resource_bases.setdefault(map_layout[index], []).append(base)
        estimates = {name: median_low(bases) for name, bases in resource_bases.items()}
        # The map and the task rows decide which resources this stage uses. The
        # config only supplies rules for the names it lists; a resource that is
        # new to the stage keeps the configured order and gets no combo bonus.
        seen = dict.fromkeys(node.resource for node in frame.nodes)
        for row in rows:
            seen.update(dict.fromkeys(row["progress"]))
        resources = tuple(
            [name for name in configured.resources if name in seen]
            + [name for name in seen if name not in configured.resources]
        )
        offsets = {name: index for index, name in enumerate(resources)}
        bonuses = dict(zip(configured.resources, configured.combo_bonus))
        default_base = map_base if map_base is not None else median_low(
            site.base for site in configured.sites)
        sites = tuple(Site(
            f"{index}号{node.resource}点", offsets[node.resource],
            known_bases.get(index, estimates.get(
                node.resource,
                map_base or fallback.get(node.resource, default_base))),
            node.blocked or (index == frame.position and current_base == 0),
        ) for index, node in enumerate(frame.nodes))
        tasks = tuple(
            Task(
                tuple(row["progress"].get(resource, (0, 0))[1] for resource in resources),
                row["points"], False,
                tuple(row["progress"].get(resource, (0, 0))[0] for resource in resources),
            )
            for row in rows
            if any(done < needed for done, needed in row["progress"].values())
        )
        rules = replace(configured, resources=resources, sites=sites, tasks=tasks,
                        combo_bonus=tuple(bonuses.get(name, 0) for name in resources),
                        multipliers={turn: tuple(dict(zip(configured.resources, values)).get(name, 1)
                                                 for name in resources)
                                     for turn, values in configured.multipliers.items()},
                        hand_size=dealt_size, total_rounds=total_rounds, target=target,
                        observed_score=score, lock_move_during_collection=followup_move_blocked,
                        finish_combo_before_move=False, refresh_tasks=True,
                        unstable_map=unstable_map, exhaustion_history=tuple(exhaustion_history),
                        draw_history=(*configured.draw_history, *observed_deals))
        state = State(frame.position, (0,) * len(resources), frame.hand, collection)
        if not set(state.hand) <= set(rules.deck):
            raise RecognitionError("识别出的点数不在配置的发牌范围内")
        samples = 0 if args.auto and collection > 0 else args.samples
        planning_started = time.perf_counter()
        plan = choose(rules, state, current, random.Random(args.seed + current), samples, args.beam)
        result = report(rules, state, plan, current)
        result["planning_ms"] = round((time.perf_counter() - planning_started) * 1000, 1)
        result["detected_rounds"] = total_rounds
        result["detected_rebuild"] = {"current": detected_hud[0], "target": detected_hud[1]}
        result["detected_tasks"] = detected_hud[2]
        if new_tasks:
            result["new_tasks"] = new_tasks
        if hud != detected_hud:
            result["planner_tasks"] = rows
        result["detected_position"] = frame.position
        result["detected_map"] = [
            {"resource": node.resource, "x": node.x, "y": node.y,
             "base": 0 if site.blocked else site.base, "blocked": site.blocked,
             "base_estimated": not site.blocked and index not in known_bases}
            for index, (node, site) in enumerate(zip(frame.nodes, sites))
        ]
        result["detected_cards"] = [
            {"value": card.value, "x": int(card.center[0]), "y": int(card.center[1])}
            for card in frame.cards
        ]
        if args.auto:
            cards = "、".join(map(str, frame.hand)) or "无"
            print(f"【进度】第 {current}/{total_rounds} 回合 · 重建 {score}/{target}", flush=True)
            for task in new_tasks:
                requirements = "、".join(f"{name} {done}/{need}" for name, (done, need) in task["progress"].items())
                print(f"【日志】第 {current} 回合出现新任务。{requirements}，奖励 {task['points']} 重建值。按剩余手牌重新规划。", flush=True)
            decision = explain_decision(rules, state, plan, current)
            print(f"【日志】第 {current} 回合 · 手牌 {cards}。{decision}", flush=True)
            if collection == MUST_MOVE and plan.prediction is not None:
                prediction = plan.prediction
                low, high = prediction.score_range
                print(f"【日志】按当前地图和任务试算第 {prediction.round} 回合。"
                      f"平均 {prediction.mean_score:.1f} 分，样本范围 {low}–{high} 分，"
                      f"预计达标 {prediction.target_probability:.0%}。", flush=True)
            result["decision"] = decision
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        if not args.auto:
            return
        if plan.actions:
            first = plan.actions[0]
            started = time.monotonic()
            try:
                frame = execute_round(game, vision, frame, first,
                                      probe_move=first.kind == "move" and collection > 0)
            except MoveUnavailable as exc:
                frame = exc.frame
                followup_move_blocked = True
                print("本回合的连用已结束，客户端未开放再次前进。", flush=True)
                print("【日志】客户端暂未开放再次前进，重新规划剩余手牌。", flush=True)
                continue
            except GatherUnavailable as exc:
                frame = exc.frame
                print("【日志】当前位置已耗尽，保留手牌重新规划。", flush=True)
                continue
            collection = CAN_COLLECT if first.kind == "move" else first.card
            pending_gains = dict(zip(rules.resources, first.gains))
            print(f"已确认 {first.kind} {first.card}，耗时 {time.monotonic()-started:.2f} 秒。", flush=True)
        elif current == total_rounds:
            end_round(game, vision, frame)
            time.sleep(1.2)
            if args.log:
                result_image = args.log.with_name(args.log.stem + "-settlement.png")
                game.screenshot().save(result_image)
                print(f"结算画面 {result_image}", flush=True)
            print("已点击最后一回合的结束按钮。")
            return
        else:
            started = time.monotonic()
            new_frame = deal_next(game, vision, frame, (current + 1, total_rounds))
            print(f"已确认第 {current + 1} 回合发牌，耗时 {time.monotonic()-started:.2f} 秒。", flush=True)
            if not same_layout(frame, new_frame):
                unstable_map = True
                print(f"【日志】换回合后地图发生变化，已重新识别 {len(new_frame.nodes)} 个节点，按新地图规划。", flush=True)
            frame = new_frame
            current += 1
            dealt_size = len(frame.hand)
            if set(frame.hand) <= set(configured.deck):
                observed_deals.append(frame.hand)
            collection = MUST_MOVE
            followup_move_blocked = False
            previous_hud = None


def run_automatic(path, stop_event):
    from types import SimpleNamespace
    from rebuild_vision import WindowsGame

    rules, state, _ = read_game(path)
    args = SimpleNamespace(auto=True, screenshot=None, resume_collection=MUST_MOVE,
                           samples=48, seed=1, beam=24, log=None)
    with WindowsGame("明日方舟", follow_focus=True, stop_event=stop_event) as game:
        run_vision(args, rules, state, game)



def main():
    parser = argparse.ArgumentParser(description="火车站重建小游戏决策器")
    parser.add_argument("game", type=Path, help="填写地图、规则与实况的 JSON 文件")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--simulate", action="store_true", help="按配置模拟发牌并执行至最后一回合")
    mode.add_argument("--play", action="store_true", help="每回合输入实际新牌并显示操作顺序")
    mode.add_argument("--screenshot", type=Path, help="从图片识别手牌和落点，输出计划")
    mode.add_argument("--live", action="store_true", help="从游戏窗口识别并预览计划")
    mode.add_argument("--auto", action="store_true", help="从游戏窗口识别并自动点击")
    parser.add_argument("--elevate", action="store_true", help="通过 Windows UAC 以管理员权限启动自动模式")
    parser.add_argument("--resume-collection", type=int, choices=range(-1, 6), default=MUST_MOVE,
                        help="续跑时的采集状态，-1 先移动，0 已移动，1–5 为刚用过的采集牌")
    parser.add_argument("--log", type=Path, help="将窗口模式的运行结果写入日志")
    parser.add_argument("--stop-file", type=Path, help="收到此文件时安全中断自动运行")
    parser.add_argument("--window", default="明日方舟", help="游戏窗口标题")
    parser.add_argument("--samples", type=int, default=48, help="预估下一回合的发牌样本数，0 表示只算本回合")
    parser.add_argument("--beam", type=int, default=24, help="参与下一回合预估的高分候选数")
    parser.add_argument("--seed", type=int, default=1, help="固定模拟与预估所用的随机种子")
    args = parser.parse_args()
    if args.samples < 0 or args.beam < 1:
        parser.error("--samples 必须非负，--beam 必须为正数")
    if args.elevate and not args.auto:
        parser.error("--elevate 只适用于 --auto")
    try:
        rules, state, turn = read_game(args.game)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))

    if args.auto:
        import ctypes
        import os
        import subprocess

        shell = ctypes.WinDLL("shell32")
        if not shell.IsUserAnAdmin():
            if not args.elevate:
                parser.exit(1, "《明日方舟》PC 客户端使用管理员权限。请加 --elevate，通过 Windows UAC 启动脚本。\n")
            log = args.log
            frozen = getattr(sys, "frozen", False)
            prefix = ["--worker"] if frozen else ["-X", "utf8", str(Path(__file__).resolve())]
            command = subprocess.list2cmdline([
                *prefix, str(args.game.resolve()),
                "--auto", "--window", args.window, "--samples", str(args.samples),
                "--beam", str(args.beam), "--seed", str(args.seed),
                *(["--log", str(log.resolve())] if log else []),
                "--resume-collection", str(args.resume_collection),
                *(["--stop-file", str(args.stop_file.resolve())] if args.stop_file else []),
            ])
            shell.ShellExecuteW.argtypes = (
                ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p,
                ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_int,
            )
            shell.ShellExecuteW.restype = ctypes.c_void_p
            if frozen:
                os.environ["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
            result = shell.ShellExecuteW(None, "runas", sys.executable, command, str(Path.cwd()), 0)
            if not result or result <= 32:
                parser.exit(1, f"Windows 未启动提升权限的脚本（结果 {result}）。\n")
            print(f"已启动管理员脚本。{log.resolve() if log else ''}")
            return

    if args.screenshot or args.live or args.auto:
        with ExitStack() as stack:
            if args.log:
                log_file = stack.enter_context(args.log.open("w", encoding="utf-8", buffering=1))
                stack.enter_context(redirect_stdout(log_file))
                stack.enter_context(redirect_stderr(log_file))
            try:
                return vision_mode(parser, args, rules, state)
            except Exception as exc:
                if args.auto:
                    print(f"【错误】{type(exc).__name__}：{exc}", flush=True)
                raise
            finally:
                if args.auto:
                    print("【结束】", flush=True)

    forecast_rng = random.Random(args.seed)
    deal_rng = random.Random(args.seed + 1)
    reports = []
    final_turn = rules.total_rounds if args.simulate or args.play else turn
    for current in range(turn, final_turn + 1):
        plan = choose(rules, state, current, forecast_rng, args.samples, args.beam)
        result = report(rules, state, plan, current)
        if args.play:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            reports.append(result)
        if current < final_turn:
            try:
                hand = read_hand(rules, current + 1) if args.play else draw(rules, deal_rng)
            except (EOFError, KeyboardInterrupt):
                return
            state = next_round(plan.end, hand)
    if not args.play:
        print(json.dumps(reports if args.simulate else reports[0], ensure_ascii=False, indent=2))


def vision_mode(parser, args, rules, state):
    try:
        if args.screenshot:
            run_vision(args, rules, state)
        else:
            from rebuild_vision import WindowsGame

            with WindowsGame(args.window, follow_focus=args.auto, stop_file=args.stop_file) as game:
                try:
                    run_vision(args, rules, state, game)
                except RuntimeError:
                    if args.log:
                        try:
                            game.screenshot().save(args.log.with_name(args.log.stem + "-stop.png"))
                        except (OSError, RuntimeError):
                            pass
                    raise
    except KeyboardInterrupt:
        print("已停止。")
    except ModuleNotFoundError:
        parser.exit(1, "图像识别需要依赖：python -m pip install Pillow numpy opencv-python winocr\n")
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"已停止：{exc}\n")


if __name__ == "__main__":
    main()
