"""Step 5.3 tests for replay storage, sampling and tie-breaking."""

import unittest
from dataclasses import FrozenInstanceError, replace
from random import Random

from ev_charging.agents.features import StationFeatureEncoder, feasibility
from ev_charging.agents.network import DenseLayer, for_station
from ev_charging.agents.network_policy import (
    MaskedGreedyPolicy, maximizers, select_uniform,
)
from ev_charging.agents.replay import (
    ActionMask, ReplayBuffer, Transition, build,
)
from ev_charging.config import SimulationConfig
from ev_charging.environment.arrivals import ArrivalModel
from ev_charging.environment.station import ChargingStationEnv
from ev_charging.environment.tariffs import generate_prices

SIZES = (1, 2, 3, 6)
DIMS = {1: 18, 2: 28, 3: 38, 6: 68}
ACTIONS = {n: 3 ** n for n in SIZES}


def episode(chargers: int, seed: int = 100, multiplier: float = 1.0):
    """A development-seed environment for integration diagnostics."""
    cfg = replace(SimulationConfig.for_station(chargers), random_seed=seed)
    offers = ArrivalModel(demand_multiplier=multiplier).generate(cfg)
    return ChargingStationEnv(cfg, offers, generate_prices(cfg))


def step(reward: float = -1.0, width: int = 18, count: int = 3,
         action: int = 0, terminal: bool = False) -> Transition:
    """A valid transition with the given reward and shape."""
    state = tuple(0.0 for _ in range(width))
    live = tuple(i < 2 for i in range(count))
    dead = (False,) * count
    return build(state, live, action, reward, state,
                 dead if terminal else live, terminal)


class MaskTests(unittest.TestCase):
    """Packed masks preserve exact feasibility semantics."""

    def test_pack_unpack_round_trip(self) -> None:
        for count in (3, 9, 27, 729):
            original = tuple(i % 3 != 2 for i in range(count))
            packed = ActionMask.pack(original)
            self.assertEqual(packed.unpack(), original)
            self.assertEqual(packed.size, count)
            self.assertEqual(packed.count, sum(original))
            for i, allowed in enumerate(original):
                self.assertEqual(packed.allows(i), allowed)

    def test_bit_layout_is_little_endian(self) -> None:
        self.assertEqual(ActionMask.pack((True, False, True)).bits, 0b101)
        self.assertEqual(ActionMask.pack((False, True, False)).bits, 0b010)
        self.assertEqual(ActionMask.pack((True,) * 3).bits, 0b111)

    def test_empty_mask_marks_a_terminal_state(self) -> None:
        empty = ActionMask.pack((False, False, False))
        self.assertTrue(empty.empty)
        self.assertEqual(empty.count, 0)
        self.assertFalse(ActionMask.pack((False, True)).empty)

    def test_packed_mask_is_smaller_than_a_boolean_tuple(self) -> None:
        import sys
        count = 729
        original = tuple(i % 3 != 2 for i in range(count))
        packed = ActionMask.pack(original)
        tuple_bytes = sys.getsizeof(original)
        self.assertLess(sys.getsizeof(packed.bits), tuple_bytes / 10)

    def test_mask_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            ActionMask.pack(())
        with self.assertRaises(ValueError):
            ActionMask.pack((1, 0))
        with self.assertRaises(ValueError):
            ActionMask.pack(("yes",))
        with self.assertRaises(ValueError):
            ActionMask(bits=0b1000, size=3)
        with self.assertRaises(ValueError):
            ActionMask(bits=-1, size=3)
        with self.assertRaises(ValueError):
            ActionMask(bits=0, size=0)
        with self.assertRaises(ValueError):
            ActionMask(bits=0, size=3 ** 6 + 1)
        with self.assertRaises(ValueError):
            ActionMask.pack((True, False)).allows(2)


class TransitionTests(unittest.TestCase):
    """Validation at construction, immutability afterwards."""

    def test_valid_transition_fields(self) -> None:
        t = step(reward=-12.5, action=1)
        self.assertEqual((t.action, t.reward, t.terminal), (1, -12.5, False))
        self.assertEqual((t.features, t.actions), (18, 3))
        self.assertEqual(t.mask.unpack(), (True, True, False))

    def test_executed_action_must_be_feasible(self) -> None:
        state = (0.0,) * 18
        with self.assertRaisesRegex(ValueError, "infeasible"):
            build(state, (True, True, False), 2, -1.0,
                  state, (True, True, False), False)
        with self.assertRaises(ValueError):
            build(state, (True, True, False), 3, -1.0,
                  state, (True, True, False), False)
        with self.assertRaises(ValueError):
            build(state, (True, True, False), -1, -1.0,
                  state, (True, True, False), False)

    def test_current_state_must_offer_an_action(self) -> None:
        state = (0.0,) * 18
        with self.assertRaisesRegex(ValueError, "No action was available"):
            build(state, (False, False, False), 0, -1.0,
                  state, (True, False, False), False)

    def test_terminal_flag_must_match_the_successor_mask(self) -> None:
        state = (0.0,) * 18
        live, dead = (True, True, False), (False, False, False)
        build(state, live, 0, -1.0, state, dead, True)
        build(state, live, 0, -1.0, state, live, False)
        with self.assertRaisesRegex(ValueError, "terminal must agree"):
            build(state, live, 0, -1.0, state, dead, False)
        with self.assertRaisesRegex(ValueError, "terminal must agree"):
            build(state, live, 0, -1.0, state, live, True)
        with self.assertRaises(ValueError):
            build(state, live, 0, -1.0, state, live, "yes")

    def test_live_masks_cannot_exclude_idle(self) -> None:
        live, invalid = (True, True, False), (False, True, False)
        for current, successor in ((invalid, live), (live, invalid)):
            with self.assertRaisesRegex(ValueError, "idle"):
                build([0.0], current, 1, -1.0, [0.0], successor, False)

    def test_dimensions_must_agree(self) -> None:
        with self.assertRaises(ValueError):
            build((0.0,) * 18, (True,) * 3, 0, -1.0,
                  (0.0,) * 28, (True,) * 3, False)
        with self.assertRaises(ValueError):
            build((0.0,) * 18, (True,) * 3, 0, -1.0,
                  (0.0,) * 18, (True,) * 9, False)
        with self.assertRaises(ValueError):
            build((), (True,) * 3, 0, -1.0, (), (True,) * 3, False)

    def test_nonfinite_values_are_rejected(self) -> None:
        state = (0.0,) * 18
        bad = (float("nan"),) + (0.0,) * 17
        live = (True, True, False)
        for args in (
            (bad, live, 0, -1.0, state, live, False),
            (state, live, 0, -1.0, bad, live, False),
            ((float("inf"),) + (0.0,) * 17, live, 0, -1.0, state, live, False),
            (state, live, 0, float("nan"), state, live, False),
            (state, live, 0, float("-inf"), state, live, False),
        ):
            with self.assertRaises(ValueError):
                build(*args)

    def test_rejects_non_sequence_states_and_boolean_actions(self) -> None:
        state, live = (0.0,) * 18, (True, True, False)
        with self.assertRaises(ValueError):
            build("x" * 18, live, 0, -1.0, state, live, False)
        with self.assertRaises(ValueError):
            build(state, live, True, -1.0, state, live, False)
        with self.assertRaises(ValueError):
            build(state, live, 1.0, -1.0, state, live, False)

    def test_storage_is_immutable_and_copied(self) -> None:
        source = [0.5] * 18
        mask = [True, True, False]
        t = build(source, mask, 0, -1.0, source, mask, False)
        source[0] = 99.0
        mask[2] = True
        self.assertEqual(t.state[0], 0.5)
        self.assertEqual(t.mask.unpack(), (True, True, False))
        self.assertIsInstance(t.state, tuple)
        with self.assertRaises(FrozenInstanceError):
            t.action = 2
        with self.assertRaises(FrozenInstanceError):
            t.mask = ActionMask.pack((True,) * 3)
        with self.assertRaises(TypeError):
            t.state[0] = 1.0


class BufferTests(unittest.TestCase):
    """Capacity, eviction order, sampling and shape binding."""

    def test_capacity_and_eviction_order(self) -> None:
        buf = ReplayBuffer(capacity=3, seed=1)
        self.assertEqual((len(buf), buf.added, buf.full), (0, 0, False))
        for i in range(3):
            buf.append(step(reward=float(i)))
        self.assertEqual([t.reward for t in buf], [0.0, 1.0, 2.0])
        self.assertTrue(buf.full)
        buf.append(step(reward=3.0))
        self.assertEqual(len(buf), 3)
        self.assertEqual(buf.added, 4)
        self.assertEqual([t.reward for t in buf], [1.0, 2.0, 3.0])
        buf.extend([step(reward=4.0), step(reward=5.0)])
        self.assertEqual([t.reward for t in buf], [3.0, 4.0, 5.0])
        self.assertEqual(buf.added, 6)

    def test_eviction_wraps_repeatedly(self) -> None:
        buf = ReplayBuffer(capacity=4, seed=1)
        for i in range(20):
            buf.append(step(reward=float(i)))
        self.assertEqual([t.reward for t in buf], [16.0, 17.0, 18.0, 19.0])
        self.assertEqual(buf.added, 20)

    def test_capacity_one(self) -> None:
        buf = ReplayBuffer(capacity=1, seed=1)
        buf.append(step(reward=1.0))
        buf.append(step(reward=2.0))
        self.assertEqual([t.reward for t in buf], [2.0])

    def test_sampling_is_reproducible_for_one_seed(self) -> None:
        def filled(seed: int) -> ReplayBuffer:
            buf = ReplayBuffer(capacity=20, seed=seed)
            for i in range(20):
                buf.append(step(reward=float(i)))
            return buf
        a, b, c = filled(7), filled(7), filled(8)
        first = [t.reward for t in a.sample(5)]
        self.assertEqual(first, [t.reward for t in b.sample(5)])
        self.assertNotEqual(first, [t.reward for t in c.sample(5)])
        # The stream advances, then rewinds on request.
        self.assertNotEqual(first, [t.reward for t in a.sample(5)])
        a.reset_stream()
        self.assertEqual(first, [t.reward for t in a.sample(5)])

    def test_sampling_is_without_replacement(self) -> None:
        buf = ReplayBuffer(capacity=50, seed=3)
        for i in range(50):
            buf.append(step(reward=float(i)))
        for _ in range(20):
            drawn = buf.sample(10)
            self.assertEqual(len(drawn), 10)
            self.assertEqual(len({id(t) for t in drawn}), 10)
        full = buf.sample(50)
        self.assertEqual(sorted(t.reward for t in full),
                         [float(i) for i in range(50)])

    def test_sampling_covers_the_buffer_roughly_uniformly(self) -> None:
        buf = ReplayBuffer(capacity=10, seed=5)
        for i in range(10):
            buf.append(step(reward=float(i)))
        counts = {float(i): 0 for i in range(10)}
        for _ in range(2000):
            for t in buf.sample(2):
                counts[t.reward] += 1
        # 4000 draws over 10 items: expect 400 each. A wide band still
        # catches an index that is never or always chosen.
        self.assertEqual(sum(counts.values()), 4000)
        self.assertTrue(all(250 < c < 550 for c in counts.values()),
                        counts)

    def test_invalid_batch_sizes_and_insufficient_experience(self) -> None:
        buf = ReplayBuffer(capacity=10, seed=1)
        with self.assertRaises(ValueError):
            buf.sample(1)
        for i in range(3):
            buf.append(step(reward=float(i)))
        with self.assertRaisesRegex(ValueError, "only 3 are stored"):
            buf.sample(4)
        for bad in (0, -1, 1.0, True, "2"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                buf.sample(bad)
        self.assertEqual(len(buf.sample(3)), 3)

    def test_warmup_gate(self) -> None:
        buf = ReplayBuffer(capacity=10, seed=1)
        self.assertFalse(buf.ready(5))
        for i in range(5):
            buf.append(step(reward=float(i)))
        self.assertTrue(buf.ready(5))
        self.assertFalse(buf.ready(6))
        for bad in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                buf.ready(bad)

    def test_construction_rejects_invalid_arguments(self) -> None:
        for bad in (0, -1, 1.5, True, "10"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                ReplayBuffer(capacity=bad, seed=1)
        for bad in (1.5, True, "7", None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                ReplayBuffer(capacity=10, seed=bad)
        with self.assertRaises(ValueError):
            ReplayBuffer(capacity=10, seed=1, features=0)

    def test_only_validated_transitions_are_accepted(self) -> None:
        buf = ReplayBuffer(capacity=4, seed=1)
        for bad in ("transition", 3, None, (0.0, 1.0)):
            with self.assertRaises(ValueError, msg=repr(bad)):
                buf.append(bad)
        self.assertEqual(len(buf), 0)

    def test_station_configurations_cannot_mix(self) -> None:
        buf = ReplayBuffer(capacity=10, seed=1)
        buf.append(step(width=18, count=3))
        self.assertEqual((buf.features, buf.actions), (18, 3))
        with self.assertRaisesRegex(ValueError, "does not match"):
            buf.append(step(width=28, count=9))
        with self.assertRaises(ValueError):
            buf.append(step(width=18, count=9))
        with self.assertRaises(ValueError):
            buf.append(step(width=38, count=3))
        self.assertEqual(len(buf), 1)

    def test_declared_shape_is_enforced_from_the_first_append(self) -> None:
        buf = ReplayBuffer(capacity=4, seed=1, features=28, actions=9)
        with self.assertRaises(ValueError):
            buf.append(step(width=18, count=3))
        buf.append(step(width=28, count=9))
        self.assertEqual(len(buf), 1)

    def test_partial_shape_and_failed_first_append(self) -> None:
        for features, actions in ((18, None), (None, 3)):
            buf = ReplayBuffer(2, seed=1, features=features, actions=actions)
            with self.assertRaises(ValueError):
                buf.append(step(width=28, count=9))
            self.assertEqual((buf.features, buf.actions), (features, actions))
            self.assertEqual((buf.added, tuple(buf)), (0, ()))
            buf.append(step())
            self.assertEqual((buf.features, buf.actions), (18, 3))
            buf.clear()
            self.assertEqual((buf.features, buf.actions), (features, actions))

    def test_rejection_preserves_batch_shape_contents_and_cursor(self) -> None:
        buf = ReplayBuffer(2, seed=1)
        with self.assertRaises(ValueError):
            buf.extend([step(), step(count=9)])
        self.assertEqual((buf.features, buf.actions), (None, None))
        self.assertEqual(buf.added, 0)
        buf.extend([step(-1), step(-2), step(-3)])
        for bad in (None, step(width=28), step(count=9)):
            with self.assertRaises(ValueError):
                buf.extend([step(-4), bad])
            self.assertEqual(tuple(buf), (step(-2), step(-3)))
            self.assertEqual((buf.features, buf.actions), (18, 3))
            self.assertEqual(buf.added, 3)
        buf.append(step(-5))
        self.assertEqual(tuple(buf), (step(-3), step(-5)))

    def test_clear_unbinds_the_shape(self) -> None:
        buf = ReplayBuffer(capacity=4, seed=1)
        buf.append(step(width=18, count=3))
        buf.clear()
        self.assertEqual((len(buf), buf.added, buf.features), (0, 0, None))
        buf.append(step(width=28, count=9))
        self.assertEqual(buf.features, 28)

    def test_iteration_returns_a_snapshot(self) -> None:
        buf = ReplayBuffer(capacity=2, seed=1)
        buf.append(step(reward=1.0))
        snapshot = list(buf)
        buf.append(step(reward=2.0))
        buf.append(step(reward=3.0))
        self.assertEqual([t.reward for t in snapshot], [1.0])

    def test_all_four_station_sizes_are_supported(self) -> None:
        for n in SIZES:
            buf = ReplayBuffer(capacity=5, seed=n)
            for i in range(5):
                buf.append(step(reward=float(i), width=DIMS[n],
                                count=ACTIONS[n]))
            self.assertEqual((buf.features, buf.actions),
                             (DIMS[n], ACTIONS[n]))
            self.assertEqual(len(buf.sample(3)), 3)

    def test_terminal_transitions_are_stored_and_sampled(self) -> None:
        buf = ReplayBuffer(capacity=4, seed=2)
        buf.append(step(reward=-1.0))
        buf.append(step(reward=-50.0, terminal=True))
        stored = list(buf)
        self.assertEqual([t.terminal for t in stored], [False, True])
        self.assertTrue(stored[1].next_mask.empty)
        self.assertFalse(stored[0].next_mask.empty)
        self.assertEqual(len(buf.sample(2)), 2)


class TieBreakingTests(unittest.TestCase):
    """Seeded uniform choice among feasible maxima, as in Phase 4."""

    def test_maximizers_are_exact_and_feasible(self) -> None:
        values = [5.0, 5.0, 1.0, 5.0]
        self.assertEqual(maximizers(values, (True, True, True, True)),
                         (0, 1, 3))
        self.assertEqual(maximizers(values, (False, True, True, False)),
                         (1,))
        # An infeasible higher value never wins.
        self.assertEqual(maximizers([9.0, 2.0], (False, True)), (1,))

    def test_maximizers_reject_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            maximizers([1.0], (True, True))
        with self.assertRaises(ValueError):
            maximizers([1.0, 2.0], (False, False))
        with self.assertRaises(ValueError):
            maximizers([1.0, float("nan")], (True, True))
        with self.assertRaises(ValueError):
            maximizers([1.0, 2.0], (1, 0))

    def test_uniform_choice_is_seeded_and_reproducible(self) -> None:
        net = for_station(2, 28, hidden=())
        net.layers[-1] = DenseLayer([[0.0] * 28 for _ in range(9)],
                                    [1.0] * 9)
        mask = (True,) * 9
        first = [select_uniform(net, [0.0] * 28, mask, Random(13))
                 for _ in range(1)]
        again = [select_uniform(net, [0.0] * 28, mask, Random(13))
                 for _ in range(1)]
        self.assertEqual(first, again)
        stream = Random(5)
        draws = [select_uniform(net, [0.0] * 28, mask, stream)
                 for _ in range(200)]
        self.assertGreater(len(set(draws)), 1)
        self.assertTrue(all(mask[d] for d in draws))

    def test_uniform_choice_covers_every_tied_maximum(self) -> None:
        net = for_station(2, 28, hidden=())
        net.layers[-1] = DenseLayer([[0.0] * 28 for _ in range(9)],
                                    [1.0, 1.0, 0.0, 1.0] + [0.0] * 5)
        mask = (True,) * 9
        stream = Random(3)
        draws = [select_uniform(net, [0.0] * 28, mask, stream)
                 for _ in range(600)]
        self.assertEqual(set(draws), {0, 1, 3})
        for index in (0, 1, 3):
            self.assertGreater(draws.count(index), 120)

    def test_single_maximum_needs_no_draw(self) -> None:
        net = for_station(1, 18, hidden=())
        net.layers[-1] = DenseLayer([[0.0] * 18 for _ in range(3)],
                                    [0.0, 9.0, 0.0])
        before = Random(1)
        state = before.getstate()
        self.assertEqual(select_uniform(net, [0.0] * 18,
                                        (True, True, True), before), 1)
        self.assertEqual(before.getstate(), state)

    def test_selection_rejects_terminal_and_bad_streams(self) -> None:
        net = for_station(1, 18)
        with self.assertRaises(ValueError):
            select_uniform(net, [0.0] * 18, (False, False, False), Random(1))
        with self.assertRaises(ValueError):
            select_uniform(net, [0.0] * 18, (True, True, True), "stream")
        with self.assertRaises(ValueError):
            select_uniform(net, [0.0] * 18, (True, True), Random(1))


class PolicyTests(unittest.TestCase):
    """The policy satisfies the project's scheduling contract."""

    def policy(self, chargers: int, seed: int = 4):
        env = episode(chargers)
        encoder = StationFeatureEncoder(env.public_info)
        net = for_station(chargers, encoder.dimension, hidden=(8,), seed=1)
        return env, MaskedGreedyPolicy(net, encoder, seed=seed)

    def test_runs_a_full_episode_inside_the_mask(self) -> None:
        for n in SIZES:
            env, policy = self.policy(n)
            policy.reset()
            obs = env.reset()
            steps = 0
            while not env.terminated:
                index = policy.select_action(obs, env.public_info)
                self.assertTrue(obs.action_mask[index])
                self.assertEqual(
                    feasibility(obs, env.public_info).feasible,
                    obs.action_mask,
                )
                obs, *_ = env.step_index(index)
                steps += 1
            self.assertEqual(steps, 96)
            with self.assertRaises(ValueError):
                policy.select_action(obs, env.public_info)

    def test_identical_seeds_reproduce_the_action_sequence(self) -> None:
        def run(seed: int) -> list[int]:
            env, policy = self.policy(3, seed)
            policy.reset()
            obs, chosen = env.reset(), []
            while not env.terminated:
                index = policy.select_action(obs, env.public_info)
                chosen.append(index)
                obs, *_ = env.step_index(index)
            return chosen
        self.assertEqual(run(4), run(4))
        # A continuous-valued network almost never produces an exact tie,
        # so a different policy seed usually gives the same sequence.
        # The seed matters only where the draw actually fires, which is
        # covered by the constructed-tie tests above.
        self.assertEqual(len(run(9)), 96)

    def test_initialized_head_on_idle_development_trajectory(self) -> None:
        """Document how often the seeded draw actually fires."""
        for n, expected in zip(SIZES, (31, 43, 51, 68), strict=True):
            env = episode(n)
            encoder = StationFeatureEncoder(env.public_info)
            net = for_station(n, encoder.dimension, hidden=(8,), seed=1)
            obs, ties, multi = env.reset(), 0, 0
            while not env.terminated:
                if sum(obs.action_mask) > 1:
                    multi += 1
                    if len(maximizers(net.forward(encoder.encode(obs)),
                                      obs.action_mask)) > 1:
                        ties += 1
                obs, *_ = env.step_index(0)
            self.assertEqual(multi, expected)
            self.assertEqual(ties, 0)

    def test_reset_rewinds_the_policy_stream_only(self) -> None:
        env, policy = self.policy(2)
        obs = env.reset()
        first = [policy.select_action(obs, env.public_info)
                 for _ in range(30)]
        policy.reset()
        self.assertEqual(first, [policy.select_action(obs, env.public_info)
                                 for _ in range(30)])

    def test_policy_rejects_mismatched_components(self) -> None:
        env = episode(2)
        encoder = StationFeatureEncoder(env.public_info)
        with self.assertRaises(ValueError):
            MaskedGreedyPolicy(for_station(2, 18), encoder, seed=1)
        with self.assertRaises(ValueError):
            MaskedGreedyPolicy(for_station(2, 28), encoder, seed=1.5)
        with self.assertRaises(ValueError):
            MaskedGreedyPolicy("network", encoder, seed=1)
        with self.assertRaises(ValueError):
            MaskedGreedyPolicy(for_station(2, 28), "encoder", seed=1)
        policy = MaskedGreedyPolicy(for_station(2, 28), encoder, seed=1)
        with self.assertRaises(ValueError):
            policy.select_action(env.reset(), episode(3).public_info)


class StreamIsolationTests(unittest.TestCase):
    """Policy, replay and scenario randomness never share a stream."""

    def test_replay_sampling_does_not_disturb_the_policy(self) -> None:
        env = episode(2)
        encoder = StationFeatureEncoder(env.public_info)
        net = for_station(2, encoder.dimension, hidden=(8,), seed=1)
        obs = env.reset()

        def run(with_sampling: bool) -> list[int]:
            policy = MaskedGreedyPolicy(net, encoder, seed=21)
            buf = ReplayBuffer(capacity=40, seed=21)
            for i in range(40):
                buf.append(step(reward=float(i), width=encoder.dimension,
                                count=9))
            chosen = []
            for _ in range(30):
                if with_sampling:
                    buf.sample(4)
                chosen.append(policy.select_action(obs, env.public_info))
            return chosen
        self.assertEqual(run(False), run(True))

    def test_equal_seeds_isolate_state_but_repeat_draws(self) -> None:
        left, right = Random(99), Random(99)
        self.assertEqual([left.random() for _ in range(8)],
                         [right.random() for _ in range(8)])
        buf_a = ReplayBuffer(capacity=10, seed=99)
        buf_b = ReplayBuffer(capacity=10, seed=99)
        for i in range(10):
            buf_a.append(step(reward=float(i)))
            buf_b.append(step(reward=float(i)))
        net = for_station(1, 18, hidden=())
        net.layers[-1] = DenseLayer([[0.0] * 18 for _ in range(3)],
                                    [1.0, 1.0, 1.0])
        policy_stream = Random(99)
        before = [t.reward for t in buf_a.sample(3)]
        select_uniform(net, [0.0] * 18, (True, True, True), policy_stream)
        self.assertEqual(before, [t.reward for t in buf_b.sample(3)])

    def test_scenario_stream_is_untouched_by_agent_components(self) -> None:
        first = episode(2, seed=100)
        second = episode(2, seed=100)
        encoder = StationFeatureEncoder(first.public_info)
        net = for_station(2, encoder.dimension, hidden=(8,), seed=1)
        policy = MaskedGreedyPolicy(net, encoder, seed=3)
        buf = ReplayBuffer(capacity=10, seed=3)
        obs = first.reset()
        for _ in range(20):
            policy.select_action(obs, first.public_info)
        self.assertEqual(first.reset(), second.reset())


class IntegrationTests(unittest.TestCase):
    """Collect real transitions from the approved simulator."""

    def test_collect_an_episode_into_the_buffer(self) -> None:
        for n in (1, 3):
            env = episode(n)
            encoder = StationFeatureEncoder(env.public_info)
            net = for_station(n, encoder.dimension, hidden=(8,), seed=2)
            policy = MaskedGreedyPolicy(net, encoder, seed=5)
            buf = ReplayBuffer(capacity=200, seed=6)
            obs = env.reset()
            while not env.terminated:
                index = policy.select_action(obs, env.public_info)
                state = encoder.encode(obs)
                mask = obs.action_mask
                nxt, reward, *_ = env.step_index(index)
                buf.append(build(state, mask, index, reward,
                                 encoder.encode(nxt), nxt.action_mask,
                                 env.terminated))
                obs = nxt
            self.assertEqual(len(buf), 96)
            self.assertEqual(buf.features, encoder.dimension)
            self.assertEqual(buf.actions, 3 ** n)
            stored = list(buf)
            self.assertEqual(sum(t.terminal for t in stored), 1)
            self.assertTrue(stored[-1].terminal)
            self.assertTrue(stored[-1].next_mask.empty)
            for t in stored:
                self.assertTrue(t.mask.allows(t.action))
            batch = buf.sample(32)
            self.assertEqual(len(batch), 32)
            for t in batch:
                self.assertEqual(len(net.forward(list(t.state))), 3 ** n)

    def test_rewards_match_the_simulator(self) -> None:
        env = episode(1)
        encoder = StationFeatureEncoder(env.public_info)
        buf = ReplayBuffer(capacity=200, seed=1)
        obs, total = env.reset(), 0.0
        while not env.terminated:
            state, mask = encoder.encode(obs), obs.action_mask
            nxt, reward, *_ = env.step_index(0)
            buf.append(build(state, mask, 0, reward, encoder.encode(nxt),
                             nxt.action_mask, env.terminated))
            total += reward
            obs = nxt
        self.assertAlmostEqual(sum(t.reward for t in buf), total)
        self.assertAlmostEqual(
            total, env.metrics.cumulative_reward, places=9,
        )


if __name__ == "__main__":
    unittest.main()
