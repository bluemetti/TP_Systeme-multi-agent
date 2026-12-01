import unittest

from main import (
    BuyerAgent,
    CoalitionBuyerAgent,
    Communication,
    ContractNetInteraction,
    GreedyCouplage,
    Interaction,
    Performative,
    RubinsteinInteraction,
    SellerAgent,
    Service,
    StrategyProfile,
    ZeuthenStrategy,
    build_buyer_pair_values,
    coalition_discount_value,
    run_group_comparison,
)


class InteractionTests(unittest.TestCase):
    def test_final_price_is_the_offer_that_was_accepted(self):
        service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", 450)
        buyer = BuyerAgent(
            "buyer", ZeuthenStrategy(), max_budget=600, initial_offer=550)
        seller = SellerAgent(
            "seller", ZeuthenStrategy(), service, list_price=500)

        negotiation = Interaction(buyer, seller)

        self.assertEqual(negotiation.run(), "deal")
        self.assertEqual(negotiation.final_price, 550)
        self.assertEqual(buyer.agreed_price, 550)
        self.assertEqual(seller.agreed_price, 550)

    def test_rubinstein_first_mover_offer_uses_discount_factors(self):
        service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", 450)
        buyer = BuyerAgent("buyer", ZeuthenStrategy(), 600, 350)
        seller = SellerAgent("seller", ZeuthenStrategy(), service, 500)
        negotiation = RubinsteinInteraction(
            buyer, seller, buyer_discount=0.9, seller_discount=0.9)

        self.assertEqual(negotiation.run(), "deal")
        self.assertAlmostEqual(negotiation.final_price, 450 + 0.9 * 0.1 * 150 / 0.19)
        self.assertEqual(negotiation.history[0].performative, Performative.PROPOSE)
        self.assertEqual(negotiation.history[1].performative, Performative.ACCEPT)

    def test_rubinstein_has_no_deal_when_reservation_prices_do_not_overlap(self):
        service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", 650)
        buyer = BuyerAgent("buyer", ZeuthenStrategy(), 600, 350)
        seller = SellerAgent("seller", ZeuthenStrategy(), service, 700)
        negotiation = RubinsteinInteraction(buyer, seller)

        self.assertEqual(negotiation.run(), "no_deal")
        self.assertIsNone(negotiation.final_price)

    def test_contract_net_awards_lowest_eligible_bid(self):
        service_a = Service("S1", "SSA", "LYS", "2026-12-10", "AirA", 450)
        service_b = Service("S2", "SSA", "LYS", "2026-12-10", "AirB", 460)
        buyer = BuyerAgent(
            "buyer", ZeuthenStrategy(), 600, 350,
            preferred_airlines=["AirB"])
        seller_a = SellerAgent("seller-a", ZeuthenStrategy(), service_a, 500)
        seller_b = SellerAgent("seller-b", ZeuthenStrategy(), service_b, 520)
        negotiation = ContractNetInteraction(buyer, [seller_a, seller_b])

        self.assertEqual(negotiation.run(), "deal")
        self.assertIs(negotiation.winner, seller_a)
        self.assertEqual(negotiation.final_price, 500)
        self.assertIn(
            Performative.AWARD,
            [message.performative for message in negotiation.history],
        )

    def test_contract_net_refuses_services_buyer_cannot_accept_or_afford(self):
        service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", 450)
        buyer = BuyerAgent(
            "buyer", ZeuthenStrategy(), 600, 350,
            refused_airlines=["AirX"])
        seller = SellerAgent("seller", ZeuthenStrategy(), service, 500)
        negotiation = ContractNetInteraction(buyer, [seller])

        self.assertEqual(negotiation.run(), "no_deal")
        self.assertIsNone(negotiation.winner)
        self.assertEqual(
            negotiation.history[-1].performative,
            Performative.REFUSE,
        )

    def test_contract_net_uses_preference_to_break_equal_price_ties(self):
        service_a = Service("S1", "SSA", "LYS", "2026-12-10", "AirA", 450)
        service_b = Service("S2", "SSA", "LYS", "2026-12-10", "AirB", 450)
        buyer = BuyerAgent(
            "buyer", ZeuthenStrategy(), 600, 350,
            preferred_airlines=["AirB"])
        seller_a = SellerAgent("seller-a", ZeuthenStrategy(), service_a, 500)
        seller_b = SellerAgent("seller-b", ZeuthenStrategy(), service_b, 500)
        negotiation = ContractNetInteraction(buyer, [seller_a, seller_b])

        self.assertEqual(negotiation.run(), "deal")
        self.assertIs(negotiation.winner, seller_b)

    def test_refused_airline_ends_before_any_proposals(self):
        service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", 450)
        buyer = BuyerAgent(
            "buyer",
            ZeuthenStrategy(),
            max_budget=600,
            initial_offer=500,
            refused_airlines=["AirX"],
        )
        seller = SellerAgent(
            "seller", ZeuthenStrategy(), service, list_price=500)

        negotiation = Interaction(buyer, seller)

        self.assertEqual(negotiation.run(), "rejected")
        self.assertEqual(buyer.own_offers, [])
        self.assertEqual(seller.own_offers, [])


class ValidationTests(unittest.TestCase):
    def test_price_step_must_be_positive(self):
        with self.assertRaises(ValueError):
            ZeuthenStrategy(price_step=0)

    def test_zero_max_step_prevents_concessions(self):
        strategy = ZeuthenStrategy(price_step=5, max_step=0)
        utility = lambda price: max(0, 600 - price)
        opponent_utility = lambda price: max(0, price - 450)

        offer = strategy.concede(
            utility, opponent_utility, 350, 800, direction=1)

        self.assertEqual(offer, 350)

    def test_seller_list_price_cannot_be_below_service_minimum(self):
        service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", 450)

        with self.assertRaises(ValueError):
            SellerAgent("seller", ZeuthenStrategy(), service, list_price=400)

    def test_agents_do_not_accept_offers_outside_reservation_limits(self):
        service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", 450)
        buyer = BuyerAgent(
            "buyer", ZeuthenStrategy(), 600, 600, max_proposals=1)
        buyer.own_offers.append(600)
        buyer.opponent_utility = lambda price: max(0, price - 450)
        buyer_reply = buyer.respond(
            Communication("seller", "buyer", Performative.PROPOSE, 601, 1), 1)

        seller = SellerAgent(
            "seller", ZeuthenStrategy(), service, 450, max_proposals=1)
        seller.own_offers.append(450)
        seller.opponent_utility = lambda price: max(0, 600 - price)
        seller_reply = seller.respond(
            Communication("buyer", "seller", Performative.PROPOSE, 449, 1), 1)

        self.assertEqual(buyer_reply.performative, Performative.QUIT)
        self.assertEqual(seller_reply.performative, Performative.QUIT)


class CouplageTests(unittest.TestCase):
    def test_forms_disjoint_pairs_in_descending_value_order(self):
        agent_ids = ("A", "B", "C", "D")
        pair_values = {
            frozenset(("A", "B")): 10,
            frozenset(("B", "C")): 9,
            frozenset(("C", "D")): 8,
            frozenset(("A", "D")): 2,
        }

        coalitions = GreedyCouplage.form_coalitions(agent_ids, pair_values)

        self.assertEqual(
            [(coalition.members, coalition.value) for coalition in coalitions],
            [(("A", "B"), 10), (("C", "D"), 8)],
        )

    def test_non_positive_pair_value_leaves_agents_as_singletons(self):
        coalitions = GreedyCouplage.form_coalitions(
            ("A", "B"),
            {frozenset(("A", "B")): 0},
        )

        self.assertEqual(
            [(coalition.members, coalition.value) for coalition in coalitions],
            [(("A",), 0.0), (("B",), 0.0)],
        )

    def test_pair_value_is_total_savings_at_the_discounted_price(self):
        service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", 450)
        seller = SellerAgent(
            "seller", ZeuthenStrategy(), service, list_price=500)
        buyers = [
            BuyerAgent("A", ZeuthenStrategy(), 600, 350),
            BuyerAgent("B", ZeuthenStrategy(), 600, 350),
        ]

        pair_values = build_buyer_pair_values(buyers, seller, 0.05)

        self.assertEqual(pair_values[frozenset(("A", "B"))], 50)

    def test_infeasible_buyer_makes_coalition_value_zero(self):
        service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", 450)
        seller = SellerAgent(
            "seller", ZeuthenStrategy(), service, list_price=500)
        buyers = [
            BuyerAgent("A", ZeuthenStrategy(), 600, 350),
            BuyerAgent("B", ZeuthenStrategy(), 470, 350),
        ]

        self.assertEqual(coalition_discount_value(buyers, seller), 0)

    def test_group_negotiation_applies_discount_to_each_ticket(self):
        service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", 450)
        members = [
            BuyerAgent("A", ZeuthenStrategy(25), 600, 350, max_proposals=12),
            BuyerAgent("B", ZeuthenStrategy(25), 600, 350, max_proposals=12),
        ]
        baseline_total = 0
        for member in members:
            baseline_buyer = BuyerAgent(
                member.agent_id, ZeuthenStrategy(25), 600, 350,
                max_proposals=12)
            baseline_seller = SellerAgent(
                f"baseline-{member.agent_id}", ZeuthenStrategy(25),
                service, 500, max_proposals=12)
            baseline = Interaction(baseline_buyer, baseline_seller)
            self.assertEqual(baseline.run(), "deal")
            baseline_total += baseline.final_price

        group_buyer = CoalitionBuyerAgent(
            "coalition-A-B", members, ZeuthenStrategy(25), max_proposals=12)
        group_seller = SellerAgent(
            "group-seller", ZeuthenStrategy(25), service, 475,
            max_proposals=12, quantity=2)
        group_negotiation = Interaction(group_buyer, group_seller)

        self.assertEqual(group_negotiation.run(), "deal")
        self.assertEqual(group_negotiation.final_price, 475)
        self.assertEqual(group_negotiation.final_price * group_seller.quantity, 950)
        self.assertLess(group_negotiation.final_price * 2, baseline_total)

    def test_group_discount_cannot_push_price_below_seller_minimum(self):
        service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", 450)
        seller = SellerAgent(
            "seller", ZeuthenStrategy(), service, list_price=500)
        buyers = [
            BuyerAgent("A", ZeuthenStrategy(), 600, 350),
            BuyerAgent("B", ZeuthenStrategy(), 600, 350),
        ]

        self.assertEqual(coalition_discount_value(buyers, seller, 0.5), 100)

    def test_comparison_reports_individual_and_grouped_metrics_separately(self):
        profile = StrategyProfile(
            "standard", price_step=25, max_step=None, max_proposals=12)

        result = run_group_comparison(profile, discount_rate=0.05)

        self.assertEqual(result.individual.completion_rate, 1)
        self.assertEqual(result.grouped.completion_rate, 1)
        self.assertEqual(result.individual.total_price, 2000)
        self.assertEqual(result.grouped.total_price, 1900)
        self.assertEqual(result.individual.seller_gain, 200)
        self.assertEqual(result.grouped.seller_gain, 100)
        self.assertEqual(result.individual.contracts, 4)
        self.assertEqual(result.grouped.contracts, 2)

    def test_proposal_limit_changes_negotiation_completion_rate(self):
        short_profile = StrategyProfile(
            "short", price_step=25, max_step=0.10, max_proposals=4)
        sufficient_profile = StrategyProfile(
            "sufficient", price_step=25, max_step=0.10, max_proposals=5)

        short_result = run_group_comparison(short_profile, discount_rate=0.05)
        sufficient_result = run_group_comparison(
            sufficient_profile, discount_rate=0.05)

        self.assertEqual(short_result.individual.completion_rate, 0)
        self.assertEqual(sufficient_result.individual.completion_rate, 1)


if __name__ == "__main__":
    unittest.main()
