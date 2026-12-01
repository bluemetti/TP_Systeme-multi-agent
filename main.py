from enum import Enum, auto


#---======================
# DATA
class Performative(Enum):
    PROPOSE = auto()
    ACCEPT = auto()
    QUIT = auto()


class Service:
    """Plane or train ticket put on sale by a seller."""

    def __init__(self, service_id, origin, destination, date, airline, min_price):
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

        if self.max_step:
            limit = abs(my_deal) * self.max_step
            new_deal = max(min(new_deal, my_deal + limit), my_deal - limit)
        return new_deal


class Agent:
    """Shared behavior of buyers and sellers."""

    direction = 0

    def __init__(self, agent_id, strategy, max_proposals=6):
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

    def deadline_passed(self, round_number):
        return False

    def first_proposal(self, receiver):
        self.own_offers.append(self.start)
        return Communication(self.agent_id, receiver,
                             Performative.PROPOSE, self.start, 0)

    def respond(self, msg, round_number):
        opp_deal = msg.content
        my_deal = self.own_offers[-1]
        self.received_offers.append(opp_deal)

        if self.deadline_passed(round_number):
            return Communication(self.agent_id, msg.sender,
                                 Performative.QUIT, None, round_number)

        if self.utility(opp_deal) >= self.utility(my_deal):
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

    def deadline_passed(self, round_number):
        return (self.purchase_deadline is not None
                and round_number > self.purchase_deadline)

    def accepts_service(self, service):
        return service.airline not in self.refused_airlines

    def prefers(self, service):
        return service.airline in self.preferred_airlines


class SellerAgent(Agent):
    """Seller agent, represents the company or user selling the service."""

    direction = -1

    def __init__(self, agent_id, strategy, service, list_price, max_proposals=6):
        super().__init__(agent_id, strategy, max_proposals)
        self.service = service
        self.list_price = list_price

    @property
    def start(self):
        return self.list_price

    def utility(self, price):
        return max(0.0, price - self.service.min_price)


#---======================
# INTERACTION
class Interaction:
    """Monotonic Concession Protocol between a buyer and a seller."""

    def __init__(self, buyer, seller, max_rounds=50):
        self.buyer = buyer
        self.seller = seller
        self.max_rounds = max_rounds
        self.history = []
        self.outcome = None
        self.final_price = None
        buyer.opponent_utility = seller.utility
        seller.opponent_utility = buyer.utility

    def run(self):
        if not self.buyer.accepts_service(self.seller.service):
            self.outcome = "rejected"
            return self.outcome

        msg_b = self.buyer.first_proposal(self.seller.agent_id)
        msg_s = self.seller.first_proposal(self.buyer.agent_id)
        self.history += [msg_b, msg_s]

        for round_number in range(1, self.max_rounds + 1):
            reply_b = self.buyer.respond(msg_s, round_number)
            reply_s = self.seller.respond(msg_b, round_number)
            self.history += [reply_b, reply_s]
            replies = [reply_b, reply_s]

            accepted = [r.content for r in replies
                        if r.performative == Performative.ACCEPT]
            if accepted:
                self.final_price = sum(accepted) / len(accepted)
                self.buyer.agreed_price = self.final_price
                self.seller.agreed_price = self.final_price
                self.outcome = "deal"
                return self.outcome

            if any(r.performative == Performative.QUIT for r in replies):
                self.outcome = "no_deal"
                return self.outcome

            if (reply_b.content == msg_b.content
                    and reply_s.content == msg_s.content):
                self.outcome = "no_deal"
                return self.outcome

            msg_b, msg_s = reply_b, reply_s

        self.outcome = "no_deal"
        return self.outcome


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


if __name__ == "__main__":
    run_case("grid 25, no step limit, 6 proposals ", 25, None, 6)
    run_case("grid 25, 10% limit,     6 proposals ", 25, 0.10, 6)
    run_case("grid 25, 10% limit,    12 proposals ", 25, 0.10, 12)
    run_case("grid  5, no step limit, 6 proposals ", 5, None, 6)
    print()
    run_case("detail (grid 25, 10% limit, 12 proposals)", 25, 0.10, 12,
             verbose=True)