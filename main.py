import math
from dataclasses import dataclass
from enum import Enum, auto
from itertools import combinations
from typing import Optional


def _validate_price(name, value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or (not isinstance(value, int) and not math.isfinite(value))
            or value < 0):
        raise ValueError(f"{name} must be a finite non-negative number")


def _validate_positive_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_finite_number(name, value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or (not isinstance(value, int) and not math.isfinite(value))):
        raise ValueError(f"{name} must be a finite number")


#---======================
# DATA
class Performative(Enum):
    PROPOSE = auto()
    ACCEPT = auto()
    QUIT = auto()
    CFP = auto()
    BID = auto()
    AWARD = auto()
    REJECT = auto()
    REFUSE = auto()


class Service:
    """Plane or train ticket put on sale by a seller."""

    def __init__(self, service_id, origin, destination, date, airline, min_price):
        _validate_price("min_price", min_price)
        self.service_id = service_id
        self.origin = origin
        self.destination = destination
        self.date = date
        self.airline = airline
        self.min_price = min_price


#---======================
# COMMUNICATION
class Communication:
    """Message exchanged between two agents (speech act)."""

    def __init__(self, sender, receiver, performative, content, round_number):
        self.sender = sender
        self.receiver = receiver
        self.performative = performative
        self.content = content
        self.round_number = round_number

    def __repr__(self):
        c = f"{self.content:.2f}" if self.content is not None else "-"
        return (f"[{self.round_number}] {self.sender} -> {self.receiver}: "
                f"{self.performative.name} {c}")


#---======================
# INDIVIDUAL REASONING
class ZeuthenStrategy:
    """Zeuthen strategy: the agent with the smaller risk concedes."""

    def __init__(self, price_step=5.0, max_step=None):
        _validate_price("price_step", price_step)
        if price_step == 0:
            raise ValueError("price_step must be greater than zero")
        if max_step is not None and (
                isinstance(max_step, bool)
                or not isinstance(max_step, (int, float))
                or (not isinstance(max_step, int)
                    and not math.isfinite(max_step))
                or not 0 <= max_step <= 1):
            raise ValueError("max_step must be between 0 and 1")
        self.price_step = price_step
        self.max_step = max_step

    @staticmethod
    def risk(utility, own_deal, other_deal):
        u_own = utility(own_deal)
        if u_own == 0:
            return 1.0
        return (u_own - utility(other_deal)) / u_own

    def should_concede(self, my_utility, opp_utility, my_deal, opp_deal):
        return (self.risk(my_utility, my_deal, opp_deal)
                <= self.risk(opp_utility, opp_deal, my_deal))

    def concede(self, my_utility, opp_utility, my_deal, opp_deal, direction):
        candidate = my_deal
        while True:
            candidate += direction * self.price_step
            if my_utility(candidate) <= 0:
                new_deal = candidate - direction * self.price_step
                break
            if (candidate - opp_deal) * direction >= 0:
                new_deal = opp_deal
                break
            if (self.risk(opp_utility, opp_deal, candidate)
                    < self.risk(my_utility, candidate, opp_deal)):
                new_deal = candidate
                break

        if self.max_step is not None:
            limit = abs(my_deal) * self.max_step
            new_deal = max(min(new_deal, my_deal + limit), my_deal - limit)
        return new_deal


class Agent:
    """Shared behavior of buyers and sellers."""

    direction = 0

    def __init__(self, agent_id, strategy, max_proposals=6):
        _validate_positive_integer("max_proposals", max_proposals)
        self.agent_id = agent_id
        self.strategy = strategy
        self.max_proposals = max_proposals
        self.own_offers = []
        self.received_offers = []
        self.agreed_price = None
        self.opponent_utility = None

    @property
    def start(self):
        raise NotImplementedError

    def utility(self, price):
        raise NotImplementedError

    def can_accept(self, price):
        raise NotImplementedError

    def deadline_passed(self, round_number):
        return False

    def first_proposal(self, receiver):
        self.own_offers.append(self.start)
        return Communication(self.agent_id, receiver,
                             Performative.PROPOSE, self.start, 0)

    def respond(self, msg, round_number):
        if msg.performative != Performative.PROPOSE:
            raise ValueError("respond expects a PROPOSE message")
        _validate_price("offer", msg.content)
        opp_deal = msg.content
        my_deal = self.own_offers[-1] if self.own_offers else self.start
        self.received_offers.append(opp_deal)

        if self.deadline_passed(round_number):
            return Communication(self.agent_id, msg.sender,
                                 Performative.QUIT, None, round_number)

        if (self.can_accept(opp_deal)
                and self.utility(opp_deal) >= self.utility(my_deal)):
            self.agreed_price = opp_deal
            return Communication(self.agent_id, msg.sender,
                                 Performative.ACCEPT, opp_deal, round_number)

        if len(self.own_offers) >= self.max_proposals:
            return Communication(self.agent_id, msg.sender,
                                 Performative.QUIT, None, round_number)

        new_deal = my_deal
        if self.strategy.should_concede(self.utility, self.opponent_utility,
                                        my_deal, opp_deal):
            new_deal = self.strategy.concede(
                self.utility, self.opponent_utility,
                my_deal, opp_deal, self.direction)

        self.own_offers.append(new_deal)
        return Communication(self.agent_id, msg.sender,
                             Performative.PROPOSE, new_deal, round_number)


class BuyerAgent(Agent):
    """Buyer agent, represents the person p_i."""

    direction = +1

    def __init__(self, agent_id, strategy, max_budget, initial_offer,
                 purchase_deadline=None, preferred_airlines=None,
                 refused_airlines=None, max_proposals=6):
        super().__init__(agent_id, strategy, max_proposals)
        _validate_price("max_budget", max_budget)
        _validate_price("initial_offer", initial_offer)
        if initial_offer > max_budget:
            raise ValueError("initial_offer cannot exceed max_budget")
        if purchase_deadline is not None:
            if (isinstance(purchase_deadline, bool)
                    or not isinstance(purchase_deadline, int)
                    or purchase_deadline < 0):
                raise ValueError("purchase_deadline must be a non-negative integer")
        self.max_budget = max_budget
        self.initial_offer = initial_offer
        self.purchase_deadline = purchase_deadline
        self.preferred_airlines = (
            preferred_airlines if preferred_airlines is not None else [])
        self.refused_airlines = (
            refused_airlines if refused_airlines is not None else [])

    @property
    def start(self):
        return self.initial_offer

    def utility(self, price):
        return max(0.0, self.max_budget - price)

    def can_accept(self, price):
        return price <= self.max_budget

    def deadline_passed(self, round_number):
        return (self.purchase_deadline is not None
                and round_number > self.purchase_deadline)

    def accepts_service(self, service):
        return service.airline not in self.refused_airlines

    def prefers(self, service):
        return service.airline in self.preferred_airlines


class CoalitionBuyerAgent(Agent):
    """Buyer representing members purchasing identical services together."""

    direction = +1

    def __init__(self, agent_id, members, strategy, max_proposals=6):
        members = tuple(members)
        if len(members) < 2:
            raise ValueError("a buyer coalition must contain at least two members")
        super().__init__(agent_id, strategy, max_proposals)
        self.members = members
        self.max_budget = min(member.max_budget for member in members)
        self.initial_offer = min(member.initial_offer for member in members)

    @property
    def start(self):
        return self.initial_offer

    def utility(self, price):
        if price > self.max_budget:
            return 0.0
        return sum(member.max_budget - price for member in self.members)

    def can_accept(self, price):
        return price <= self.max_budget

    def deadline_passed(self, round_number):
        return any(member.deadline_passed(round_number) for member in self.members)

    def accepts_service(self, service):
        return all(member.accepts_service(service) for member in self.members)


class SellerAgent(Agent):
    """Seller agent, represents the company or user selling the service."""

    direction = -1

    def __init__(self, agent_id, strategy, service, list_price, max_proposals=6,
                 quantity=1):
        super().__init__(agent_id, strategy, max_proposals)
        _validate_price("list_price", list_price)
        if list_price < service.min_price:
            raise ValueError("list_price cannot be below the service minimum price")
        _validate_positive_integer("quantity", quantity)
        self.service = service
        self.list_price = list_price
        self.quantity = quantity

    @property
    def start(self):
        return self.list_price

    def utility(self, price):
        return self.quantity * max(0.0, price - self.service.min_price)

    def can_accept(self, price):
        return price >= self.service.min_price


#---======================
# INTERACTION
class Interaction:
    """Monotonic Concession Protocol between a buyer and a seller."""

    def __init__(self, buyer, seller, max_rounds=50):
        _validate_positive_integer("max_rounds", max_rounds)
        self.buyer = buyer
        self.seller = seller
        self.max_rounds = max_rounds
        self.history = []
        self.outcome = None
        self.final_price = None
        buyer.opponent_utility = seller.utility
        seller.opponent_utility = buyer.utility

    def _finish(self, price):
        self.final_price = price
        self.buyer.agreed_price = price
        self.seller.agreed_price = price
        self.outcome = "deal"
        return self.outcome

    def run(self):
        if not self.buyer.accepts_service(self.seller.service):
            self.outcome = "rejected"
            return self.outcome

        msg = self.buyer.first_proposal(self.seller.agent_id)
        self.history.append(msg)

        for round_number in range(1, self.max_rounds + 1):
            previous_seller_offer = (
                self.seller.own_offers[-1]
                if self.seller.own_offers else self.seller.start)
            seller_reply = self.seller.respond(msg, round_number)
            self.history.append(seller_reply)
            if seller_reply.performative == Performative.ACCEPT:
                return self._finish(msg.content)
            if seller_reply.performative == Performative.QUIT:
                self.outcome = "no_deal"
                return self.outcome

            buyer_reply = self.buyer.respond(seller_reply, round_number)
            self.history.append(buyer_reply)
            if buyer_reply.performative == Performative.ACCEPT:
                return self._finish(seller_reply.content)
            if buyer_reply.performative == Performative.QUIT:
                self.outcome = "no_deal"
                return self.outcome

            if (buyer_reply.content == msg.content
                    and seller_reply.content == previous_seller_offer):
                self.outcome = "no_deal"
                return self.outcome

            msg = buyer_reply

        self.outcome = "no_deal"
        return self.outcome


class RubinsteinInteraction:
    """Closed-form Rubinstein bargaining with the buyer as first proposer."""

    def __init__(self, buyer, seller, buyer_discount=0.9, seller_discount=0.9):
        for name, value in (
                ("buyer_discount", buyer_discount),
                ("seller_discount", seller_discount)):
            _validate_finite_number(name, value)
            if not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        self.buyer = buyer
        self.seller = seller
        self.buyer_discount = buyer_discount
        self.seller_discount = seller_discount
        self.history = []
        self.outcome = None
        self.final_price = None

    def run(self):
        if not self.buyer.accepts_service(self.seller.service):
            self.outcome = "rejected"
            return self.outcome

        minimum = self.seller.service.min_price
        maximum = self.buyer.max_budget
        if maximum < minimum:
            self.outcome = "no_deal"
            return self.outcome

        surplus = maximum - minimum
        seller_share = (
            self.seller_discount * (1 - self.buyer_discount) * surplus
            / (1 - self.buyer_discount * self.seller_discount)
        )
        self.final_price = minimum + seller_share
        proposal = Communication(
            self.buyer.agent_id, self.seller.agent_id,
            Performative.PROPOSE, self.final_price, 0)
        acceptance = Communication(
            self.seller.agent_id, self.buyer.agent_id,
            Performative.ACCEPT, self.final_price, 1)
        self.history.extend((proposal, acceptance))
        self.buyer.own_offers.append(self.final_price)
        self.seller.received_offers.append(self.final_price)
        self.buyer.agreed_price = self.final_price
        self.seller.agreed_price = self.final_price
        self.outcome = "deal"
        return self.outcome


class ContractNetInteraction:
    """Buyer-led call for proposals, bid selection, and award."""

    def __init__(self, buyer, sellers):
        self.buyer = buyer
        self.sellers = list(sellers)
        if len({seller.agent_id for seller in self.sellers}) != len(self.sellers):
            raise ValueError("seller agent IDs must be unique")
        self.history = []
        self.outcome = None
        self.final_price = None
        self.winner = None

    def run(self):
        bids = []
        for position, seller in enumerate(self.sellers):
            self.history.append(Communication(
                self.buyer.agent_id, seller.agent_id,
                Performative.CFP, None, 0))

            if (self.buyer.accepts_service(seller.service)
                    and seller.list_price <= self.buyer.max_budget):
                bid = Communication(
                    seller.agent_id, self.buyer.agent_id,
                    Performative.BID, seller.list_price, 1)
                seller.own_offers.append(seller.list_price)
                bids.append((position, seller, bid))
            else:
                bid = Communication(
                    seller.agent_id, self.buyer.agent_id,
                    Performative.REFUSE, None, 1)
            self.history.append(bid)

        if not bids:
            self.outcome = "no_deal"
            return self.outcome

        _, self.winner, winning_bid = min(
            bids,
            key=lambda item: (
                item[2].content,
                not self.buyer.prefers(item[1].service),
                item[0],
            ),
        )
        self.final_price = winning_bid.content
        self.history.append(Communication(
            self.buyer.agent_id, self.winner.agent_id,
            Performative.AWARD, self.final_price, 2))
        for _, seller, _ in bids:
            if seller is not self.winner:
                self.history.append(Communication(
                    self.buyer.agent_id, seller.agent_id,
                    Performative.REJECT, None, 2))
        self.history.append(Communication(
            self.winner.agent_id, self.buyer.agent_id,
            Performative.ACCEPT, self.final_price, 2))

        self.buyer.received_offers.append(self.final_price)
        self.buyer.agreed_price = self.final_price
        self.winner.agreed_price = self.final_price
        self.outcome = "deal"
        return self.outcome


@dataclass(frozen=True)
class Coalition:
    members: tuple
    value: float


@dataclass(frozen=True)
class StrategyProfile:
    name: str
    price_step: float
    max_step: Optional[float]
    max_proposals: int


@dataclass(frozen=True)
class NegotiationMetrics:
    participants: int
    completed_participants: int
    contracts: int
    total_price: float
    seller_gain: float

    @property
    def completion_rate(self):
        return self.completed_participants / self.participants

    @property
    def average_price_per_ticket(self):
        if self.completed_participants == 0:
            return None
        return self.total_price / self.completed_participants


@dataclass(frozen=True)
class GroupComparison:
    coalitions: tuple
    individual: NegotiationMetrics
    grouped: NegotiationMetrics


class GreedyCouplage:
    """Form disjoint pairs using precomputed coalition values."""

    @staticmethod
    def form_coalitions(agent_ids, pair_values):
        agent_ids = list(agent_ids)
        if len(set(agent_ids)) != len(agent_ids):
            raise ValueError("agent_ids must be unique")

        agent_order = {agent_id: index for index, agent_id in enumerate(agent_ids)}
        candidates = []
        for pair, value in pair_values.items():
            if not isinstance(pair, frozenset) or len(pair) != 2:
                raise ValueError("pair_values keys must be frozensets of two agent IDs")
            if not pair.issubset(agent_order):
                raise ValueError("pair_values contains an unknown agent ID")
            _validate_finite_number("coalition value", value)
            if value <= 0:
                continue

            first, second = sorted(agent_order[item] for item in pair)
            candidates.append((value, first, second))

        candidates.sort(key=lambda candidate: (-candidate[0], candidate[1], candidate[2]))

        matched = set()
        groups = []
        for value, first, second in candidates:
            if first not in matched and second not in matched:
                matched.update((first, second))
                groups.append((first, (agent_ids[first], agent_ids[second]), value))

        for index, agent_id in enumerate(agent_ids):
            if index not in matched:
                groups.append((index, (agent_id,), 0.0))

        groups.sort(key=lambda group: group[0])
        return [Coalition(members, value) for _, members, value in groups]


def discounted_unit_price(seller, discount_rate=0.05):
    _validate_finite_number("discount_rate", discount_rate)
    if not 0 <= discount_rate <= 1:
        raise ValueError("discount_rate must be between 0 and 1")
    return max(
        seller.service.min_price,
        seller.list_price * (1 - discount_rate),
    )


def coalition_discount_value(members, seller, discount_rate=0.05):
    """Return the group's savings against list price, or zero if infeasible."""
    unit_price = discounted_unit_price(seller, discount_rate)
    if len(members) < 2:
        return 0.0

    if any(not buyer.accepts_service(seller.service)
           or buyer.max_budget < unit_price for buyer in members):
        return 0.0

    return len(members) * (seller.list_price - unit_price)


def build_buyer_pair_values(buyers, seller, discount_rate=0.05):
    if len({buyer.agent_id for buyer in buyers}) != len(buyers):
        raise ValueError("buyer agent IDs must be unique")

    return {
        frozenset((first.agent_id, second.agent_id)):
            coalition_discount_value((first, second), seller, discount_rate)
        for first, second in combinations(buyers, 2)
    }


#---======================
# TEST
def run_case(label, price_step, max_step, max_proposals, verbose=False):
    flight = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", min_price=450)
    buyer = BuyerAgent(
        "buyer", ZeuthenStrategy(price_step, max_step),
        max_budget=600, initial_offer=350, max_proposals=max_proposals)
    seller = SellerAgent(
        "seller", ZeuthenStrategy(price_step), flight,
        list_price=800, max_proposals=max_proposals)

    negotiation = Interaction(buyer, seller)
    negotiation.run()

    price = (f"{negotiation.final_price:.2f}"
             if negotiation.final_price is not None else "-")
    print(f"{label}: {negotiation.outcome}, price={price}, "
          f"proposals buyer/seller={len(buyer.own_offers)}/{len(seller.own_offers)}")
    if verbose:
        for m in negotiation.history:
            print("   ", m)


def run_protocol_comparison():
    service = Service("S3", "SSA", "LYS", "2026-12-10", "AirX", 450)
    print("Interaction-protocol comparison (same buyer reservation values):")

    monotonic_buyer = BuyerAgent(
        "buyer-mcp", ZeuthenStrategy(25), 600, 350, max_proposals=12)
    monotonic_seller = SellerAgent(
        "seller-mcp", ZeuthenStrategy(25), service, 500, max_proposals=12)
    monotonic = Interaction(monotonic_buyer, monotonic_seller)
    monotonic.run()

    rubinstein_buyer = BuyerAgent(
        "buyer-rubinstein", ZeuthenStrategy(), 600, 350)
    rubinstein_seller = SellerAgent(
        "seller-rubinstein", ZeuthenStrategy(), service, 500)
    rubinstein = RubinsteinInteraction(
        rubinstein_buyer, rubinstein_seller,
        buyer_discount=0.9, seller_discount=0.9)
    rubinstein.run()

    contract_buyer = BuyerAgent(
        "buyer-cnp", ZeuthenStrategy(), 600, 350,
        preferred_airlines=["AirB"])
    contract_sellers = [
        SellerAgent(
            "seller-air-a", ZeuthenStrategy(),
            Service("S4", "SSA", "LYS", "2026-12-10", "AirA", 450), 520),
        SellerAgent(
            "seller-air-b", ZeuthenStrategy(),
            Service("S5", "SSA", "LYS", "2026-12-10", "AirB", 460), 500),
    ]
    contract_net = ContractNetInteraction(contract_buyer, contract_sellers)
    contract_net.run()

    results = (
        ("Monotonic concession + Zeuthen", monotonic, monotonic_buyer,
         monotonic_seller),
        ("Rubinstein (delta=0.9 each)", rubinstein, rubinstein_buyer,
         rubinstein_seller),
        ("Contract Net (lowest eligible bid)", contract_net, contract_buyer,
         contract_net.winner),
    )
    for label, negotiation, buyer, seller in results:
        if negotiation.final_price is None:
            print(f"   {label}: {negotiation.outcome}")
            continue
        print(
            f"   {label}: price=EUR {negotiation.final_price:.2f}, "
            f"buyer gain=EUR {buyer.utility(negotiation.final_price):.2f}, "
            f"seller gain=EUR {seller.utility(negotiation.final_price):.2f}"
        )


def run_group_comparison(profile, discount_rate=0.05):
    buyers = [
        BuyerAgent(
            f"buyer-{index}",
            ZeuthenStrategy(profile.price_step, profile.max_step),
            600, 350, max_proposals=profile.max_proposals)
        for index in range(1, 5)
    ]
    service = Service("S2", "SSA", "LYS", "2026-12-10", "AirX", 450)
    list_seller = SellerAgent(
        "seller", ZeuthenStrategy(profile.price_step), service, 500,
        max_proposals=profile.max_proposals)
    pair_values = build_buyer_pair_values(
        buyers, list_seller, discount_rate=discount_rate)
    coalitions = tuple(GreedyCouplage.form_coalitions(
        [buyer.agent_id for buyer in buyers],
        pair_values,
    ))

    buyers_by_id = {buyer.agent_id: buyer for buyer in buyers}
    individual_completed = 0
    individual_contracts = 0
    individual_total = 0.0
    individual_seller_gain = 0.0
    for buyer in buyers:
        baseline_buyer = BuyerAgent(
            buyer.agent_id,
            ZeuthenStrategy(profile.price_step, profile.max_step),
            buyer.max_budget, buyer.initial_offer,
            max_proposals=profile.max_proposals)
        baseline_seller = SellerAgent(
            f"baseline-{buyer.agent_id}",
            ZeuthenStrategy(profile.price_step),
            service, 500, max_proposals=profile.max_proposals)
        baseline = Interaction(baseline_buyer, baseline_seller)
        if baseline.run() == "deal":
            individual_completed += 1
            individual_contracts += 1
            individual_total += baseline.final_price
            individual_seller_gain += baseline_seller.utility(baseline.final_price)

    grouped_completed = 0
    grouped_contracts = 0
    grouped_total = 0.0
    grouped_seller_gain = 0.0
    for coalition in coalitions:
        coalition_buyers = [buyers_by_id[agent_id] for agent_id in coalition.members]
        quantity = len(coalition_buyers)
        group_strategy = ZeuthenStrategy(profile.price_step, profile.max_step)
        if quantity == 1:
            group_buyer = BuyerAgent(
                coalition_buyers[0].agent_id,
                group_strategy,
                coalition_buyers[0].max_budget,
                coalition_buyers[0].initial_offer,
                max_proposals=profile.max_proposals)
        else:
            group_buyer = CoalitionBuyerAgent(
                f"coalition-{coalition.members}", coalition_buyers,
                group_strategy,
                max_proposals=profile.max_proposals)

        group_list_price = (
            list_seller.list_price if quantity == 1
            else discounted_unit_price(list_seller, discount_rate)
        )
        group_seller = SellerAgent(
            f"group-{coalition.members}", ZeuthenStrategy(profile.price_step),
            service, group_list_price, max_proposals=profile.max_proposals,
            quantity=quantity)
        negotiation = Interaction(group_buyer, group_seller)
        if negotiation.run() == "deal":
            grouped_completed += quantity
            grouped_contracts += 1
            grouped_total += negotiation.final_price * quantity
            grouped_seller_gain += group_seller.utility(negotiation.final_price)

    return GroupComparison(
        coalitions=coalitions,
        individual=NegotiationMetrics(
            participants=len(buyers),
            completed_participants=individual_completed,
            contracts=individual_contracts,
            total_price=individual_total,
            seller_gain=individual_seller_gain,
        ),
        grouped=NegotiationMetrics(
            participants=len(buyers),
            completed_participants=grouped_completed,
            contracts=grouped_contracts,
            total_price=grouped_total,
            seller_gain=grouped_seller_gain,
        ),
    )


def print_group_comparison(profile, discount_rate=0.05):
    result = run_group_comparison(profile, discount_rate)
    print(f"{profile.name} (discount={discount_rate:.0%}, "
          f"step={profile.price_step}, max_step={profile.max_step}, "
          f"max_proposals={profile.max_proposals})")
    for label, metrics in (
            ("individual", result.individual),
            ("grouped", result.grouped)):
        average = metrics.average_price_per_ticket
        average_text = f"{average:.2f}" if average is not None else "-"
        print(
            f"   {label}: completion={metrics.completion_rate:.0%}, "
            f"contracts={metrics.contracts}, "
            f"avg/ticket=EUR {average_text}, "
            f"total=EUR {metrics.total_price:.2f}, "
            f"seller gain=EUR {metrics.seller_gain:.2f}"
        )
    savings = result.individual.total_price - result.grouped.total_price
    if (result.individual.completed_participants == result.individual.participants
            and result.grouped.completed_participants == result.grouped.participants):
        print(f"   savings vs individual: EUR {savings:.2f}")
    print("   coalitions: " + ", ".join(
        "{" + ", ".join(coalition.members) + "}"
        for coalition in result.coalitions
    ))
    return result


if __name__ == "__main__":
    run_case("grid 25, no step limit, 6 proposals ", 25, None, 6)
    run_case("grid 25, 10% limit,     6 proposals ", 25, 0.10, 6)
    run_case("grid 25, 10% limit,    12 proposals ", 25, 0.10, 12)
    run_case("grid  5, no step limit, 6 proposals ", 5, None, 6)
    print()
    run_case("detail (grid 25, 10% limit, 12 proposals)", 25, 0.10, 12,
             verbose=True)
    print()
    run_protocol_comparison()
    print()
    print("Strategy comparison at a fixed 5% coalition discount:")
    profiles = (
        StrategyProfile("standard", 25, None, 12),
        StrategyProfile("10%-concession-limit", 25, 0.10, 12),
        StrategyProfile("fine-step", 5, None, 12),
        StrategyProfile("10%-limit-four-proposals", 25, 0.10, 4),
        StrategyProfile("five-proposal-limit", 25, None, 5),
    )
    for profile in profiles:
        print_group_comparison(profile)
    print()
    print("Discount comparison with the same strategy:")
    for discount_rate in (0.0, 0.05, 0.10):
        print_group_comparison(profiles[0], discount_rate)