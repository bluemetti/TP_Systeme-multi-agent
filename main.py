"""Modélise des négociations multi-agents et compare leurs résultats."""

import math
from dataclasses import dataclass
from enum import Enum, auto
from itertools import combinations
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def _validate_price(name, value):
    """Vérifie qu'un prix est numérique, fini et positif ou nul."""
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or (not isinstance(value, int) and not math.isfinite(value))
            or value < 0):
        raise ValueError(f"{name} must be a finite non-negative number")


def _validate_positive_integer(name, value):
    """Vérifie qu'une valeur est un entier strictement positif."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_finite_number(name, value):
    """Vérifie qu'une valeur est numérique et finie."""
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or (not isinstance(value, int) and not math.isfinite(value))):
        raise ValueError(f"{name} must be a finite number")


# ---======================
# DONNÉES
class Performative(Enum):
    """Actes de communication utilisés par les protocoles."""

    PROPOSE = auto()
    ACCEPT = auto()
    QUIT = auto()
    CFP = auto()
    BID = auto()
    AWARD = auto()
    REJECT = auto()
    REFUSE = auto()


class Service:
    """Billet d'avion ou de train proposé à la vente."""

    def __init__(self, service_id, origin, destination, date, airline, min_price):
        """Enregistre les caractéristiques du service et son prix plancher."""
        _validate_price("min_price", min_price)
        self.service_id = service_id
        self.origin = origin
        self.destination = destination
        self.date = date
        self.airline = airline
        self.min_price = min_price


# ---======================
# COMMUNICATION
class Communication:
    """Message échangé entre deux agents au cours d'une négociation."""

    def __init__(self, sender, receiver, performative, content, round_number):
        """Enregistre l'émetteur, le destinataire, l'acte et le contenu."""
        self.sender = sender
        self.receiver = receiver
        self.performative = performative
        self.content = content
        self.round_number = round_number

    def __repr__(self):
        """Formate le message pour faciliter sa lecture dans les journaux."""
        c = f"{self.content:.2f}" if self.content is not None else "-"
        return (f"[{self.round_number}] {self.sender} -> {self.receiver}: "
                f"{self.performative.name} {c}")


# ---======================
# RAISONNEMENT INDIVIDUEL
class ZeuthenStrategy:
    """Stratégie de Zeuthen : l'agent au risque le plus faible concède."""

    def __init__(self, price_step=5.0, max_step=None):
        """Configure le pas de concession et sa limite relative facultative."""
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
        """Calcule le risque de refuser l'offre de l'autre agent."""
        u_own = utility(own_deal)
        if u_own <= 0:
            return 1.0
        return (u_own - utility(other_deal)) / u_own

    def should_concede(self, my_utility, opp_utility, my_deal, opp_deal):
        """Détermine si l'agent doit concéder selon les risques comparés."""
        return (self.risk(my_utility, my_deal, opp_deal)
                <= self.risk(opp_utility, opp_deal, my_deal))

    def concede(self, my_utility, opp_utility, my_deal, opp_deal, direction):
        """Calcule une nouvelle offre en respectant les limites définies."""
        max_allowed_delta = (abs(my_deal) * self.max_step
                             if self.max_step is not None else float("inf"))
        candidate = my_deal

        while True:
            next_candidate = candidate + direction * self.price_step
            if abs(next_candidate - my_deal) > max_allowed_delta:
                # La limite de concession est atteinte : applique le plafond.
                new_deal = my_deal + direction * max_allowed_delta
                if my_utility(new_deal) <= 0:
                    new_deal = candidate
                break

            candidate = next_candidate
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

        return new_deal


class Agent:
    """Comportement commun aux acheteurs et aux vendeurs."""

    direction = 0

    def __init__(self, agent_id, strategy, max_proposals=6):
        """Initialise l'agent, sa stratégie et ses historiques d'offres."""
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
        """Renvoie le prix de départ défini par la classe spécialisée."""
        raise NotImplementedError

    def utility(self, price):
        """Renvoie l'utilité de l'agent pour le prix donné."""
        raise NotImplementedError

    def can_accept(self, price):
        """Indique si l'agent peut accepter le prix donné."""
        raise NotImplementedError

    def deadline_passed(self, round_number):
        """Indique si l'échéance propre à l'agent est dépassée."""
        return False

    def first_proposal(self, receiver):
        """Enregistre et envoie l'offre initiale."""
        self.own_offers.append(self.start)
        return Communication(self.agent_id, receiver,
                             Performative.PROPOSE, self.start, 0)

    def respond(self, msg, round_number):
        """Répond à une offre par une acceptation, un retrait ou une contre-offre."""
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
    """Agent acheteur représentant une personne."""

    direction = +1

    def __init__(self, agent_id, strategy, max_budget, initial_offer,
                 purchase_deadline=None, preferred_airlines=None,
                 refused_airlines=None, max_proposals=6):
        """Configure le budget, l'offre initiale, les délais et préférences."""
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
        """Renvoie l'offre initiale de l'acheteur."""
        return self.initial_offer

    def utility(self, price):
        """Calcule le surplus de l'acheteur, sans valeur négative."""
        return max(0.0, self.max_budget - price)

    def can_accept(self, price):
        """Vérifie que le prix ne dépasse pas le budget."""
        return price <= self.max_budget

    def deadline_passed(self, round_number):
        """Vérifie si la date limite d'achat est dépassée."""
        return (self.purchase_deadline is not None
                and round_number > self.purchase_deadline)

    def accepts_service(self, service):
        """Vérifie que l'acheteur n'a pas refusé la compagnie du service."""
        return service.airline not in self.refused_airlines

    def prefers(self, service):
        """Indique si la compagnie du service figure parmi les préférées."""
        return service.airline in self.preferred_airlines

    def private_couplage_gain(self, service, discounted_price, list_price):
        """Évalue l'intérêt d'un couplage sans divulguer le budget maximal."""
        if not self.accepts_service(service) or discounted_price > self.max_budget:
            return 0.0
        # Le gain combine l'économie réalisée et un éventuel bonus de préférence.
        base_gain = max(0.0, list_price - discounted_price)
        preference_bonus = 5.0 if self.prefers(service) else 0.0
        return base_gain + preference_bonus


class CoalitionBuyerAgent(Agent):
    """Acheteur représentant des membres qui achètent le même service."""

    direction = +1

    def __init__(self, agent_id, members, strategy, max_proposals=6):
        """Crée la coalition et calcule ses contraintes communes."""
        members = tuple(members)
        if len(members) < 2:
            raise ValueError("a buyer coalition must contain at least two members")
        super().__init__(agent_id, strategy, max_proposals)
        self.members = members
        self.max_budget = min(member.max_budget for member in members)
        self.initial_offer = min(member.initial_offer for member in members)

    @property
    def start(self):
        """Renvoie l'offre initiale la plus prudente des membres."""
        return self.initial_offer

    def utility(self, price):
        """Calcule l'utilité moyenne par membre pour le prix proposé."""
        if price > self.max_budget:
            return 0.0
        return sum(member.max_budget - price for member in self.members) / len(self.members)

    def can_accept(self, price):
        """Vérifie le prix par rapport au budget du membre le plus contraint."""
        return price <= self.max_budget

    def deadline_passed(self, round_number):
        """Vérifie si au moins un membre a dépassé son échéance."""
        return any(member.deadline_passed(round_number) for member in self.members)

    def accepts_service(self, service):
        """Vérifie que chaque membre accepte le service."""
        return all(member.accepts_service(service) for member in self.members)

    def prefers(self, service):
        """Indique si au moins un membre préfère le service."""
        return any(member.prefers(service) for member in self.members)


class SellerAgent(Agent):
    """Agent vendeur représentant l'entreprise ou la personne qui vend."""

    direction = -1

    def __init__(self, agent_id, strategy, service, list_price, max_proposals=6,
                 quantity=1):
        """Configure le service, le tarif affiché et la quantité disponible."""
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
        """Renvoie le tarif affiché par le vendeur."""
        return self.list_price

    def utility(self, price):
        """Calcule le gain total du vendeur pour la quantité vendue."""
        return self.quantity * max(0.0, price - self.service.min_price)

    def can_accept(self, price):
        """Vérifie que le prix respecte le minimum fixé par le vendeur."""
        return price >= self.service.min_price


# ---======================
# PROTOCOLES D'INTERACTION
class Interaction:
    """Protocole de concessions monotones entre un acheteur et un vendeur."""

    def __init__(self, buyer, seller, max_rounds=50):
        """Prépare la négociation et relie les fonctions d'utilité adverses."""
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
        """Enregistre le prix convenu et clôt la négociation."""
        self.final_price = price
        self.buyer.agreed_price = price
        self.seller.agreed_price = price
        self.outcome = "deal"
        return self.outcome

    def run(self):
        """Exécute les échanges jusqu'à un accord, un retrait ou une impasse."""
        if not self.buyer.accepts_service(self.seller.service):
            self.outcome = "rejected"
            return self.outcome

        msg = self.buyer.first_proposal(self.seller.agent_id)
        self.history.append(msg)

        for round_number in range(1, self.max_rounds + 1):
            # Cette valeur sert à détecter une négociation qui ne progresse plus.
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
    """Négociation de Rubinstein en forme fermée, initiée par l'acheteur."""

    def __init__(self, buyer, seller, buyer_discount=0.9, seller_discount=0.9):
        """Valide les facteurs d'actualisation et initialise l'historique."""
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
        """Calcule le prix d'équilibre et enregistre l'accord correspondant."""
        if not self.buyer.accepts_service(self.seller.service):
            self.outcome = "rejected"
            return self.outcome

        minimum = self.seller.service.min_price
        maximum = self.buyer.max_budget
        if maximum < minimum:
            self.outcome = "no_deal"
            return self.outcome

        # Le surplus est réparti selon les facteurs d'actualisation des parties.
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
    """Appel d'offres piloté par l'acheteur, suivi du choix et de l'attribution."""

    def __init__(self, buyer, sellers):
        """Initialise l'acheteur, les vendeurs participants et le résultat."""
        self.buyer = buyer
        self.sellers = list(sellers)
        if len({seller.agent_id for seller in self.sellers}) != len(self.sellers):
            raise ValueError("seller agent IDs must be unique")
        self.history = []
        self.outcome = None
        self.final_price = None
        self.winner = None

    def run(self):
        """Collecte les offres, sélectionne la meilleure et attribue le contrat."""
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

        # À prix égal, la préférence de l'acheteur puis l'ordre départagent les offres.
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


# ---======================
# FORMATION DES COALITIONS (COUPLAGE)
@dataclass(frozen=True)
class Coalition:
    """Coalition constituée et estimation de son gain mutuel."""

    members: tuple
    value: float


@dataclass(frozen=True)
class StrategyProfile:
    """Paramètres d'une stratégie de négociation comparée."""

    name: str
    price_step: float
    max_step: Optional[float]
    max_proposals: int


@dataclass(frozen=True)
class NegotiationMetrics:
    """Indicateurs agrégés d'une série de négociations."""

    participants: int
    completed_participants: int
    contracts: int
    total_price: float
    seller_gain: float

    @property
    def completion_rate(self):
        """Renvoie la proportion de participants ayant obtenu un contrat."""
        return self.completed_participants / self.participants

    @property
    def average_price_per_ticket(self):
        """Renvoie le prix moyen par billet, ou zéro en l'absence de vente."""
        if self.completed_participants == 0:
            return 0.0
        return self.total_price / self.completed_participants


@dataclass(frozen=True)
class GroupComparison:
    """Résultats comparés des négociations individuelles et groupées."""

    coalitions: tuple
    individual: NegotiationMetrics
    grouped: NegotiationMetrics


class GreedyCouplage:
    """Appariement glouton sans divulgation des budgets individuels."""

    @staticmethod
    def form_coalitions(buyers, seller, discount_rate=0.05):
        """Forme les coalitions les plus avantageuses sans doublons."""
        agent_ids = [b.agent_id for b in buyers]
        if len(set(agent_ids)) != len(agent_ids):
            raise ValueError("agent_ids must be unique")

        unit_price = discounted_unit_price(seller, discount_rate)
        candidates = []

        # Chaque paire évalue en privé son gain potentiel avec le prix remisé.
        for i, j in combinations(range(len(buyers)), 2):
            gain_i = buyers[i].private_couplage_gain(
                seller.service, unit_price, seller.list_price)
            gain_j = buyers[j].private_couplage_gain(
                seller.service, unit_price, seller.list_price)

            if gain_i > 0 and gain_j > 0:
                # Une paire n'est admissible que si ses deux membres y gagnent.
                pair_value = gain_i + gain_j
                candidates.append((pair_value, i, j))

        # Examine d'abord les paires au gain mutuel le plus élevé.
        candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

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
    """Applique une remise au tarif affiché sans franchir le prix plancher."""
    _validate_finite_number("discount_rate", discount_rate)
    if not 0 <= discount_rate <= 1:
        raise ValueError("discount_rate must be between 0 and 1")
    return max(
        seller.service.min_price,
        seller.list_price * (1 - discount_rate),
    )


# ---======================
# EXPÉRIENCES ET INDICATEURS
def create_heterogeneous_buyers(profile):
    """Crée des acheteurs aux budgets et préférences variés."""
    return [
        BuyerAgent("B1", ZeuthenStrategy(profile.price_step, profile.max_step),
                   max_budget=540, initial_offer=350, preferred_airlines=["AirX"],
                   max_proposals=profile.max_proposals),
        BuyerAgent("B2", ZeuthenStrategy(profile.price_step, profile.max_step),
                   max_budget=495, initial_offer=340,
                   max_proposals=profile.max_proposals),
        BuyerAgent("B3", ZeuthenStrategy(profile.price_step, profile.max_step),
                   max_budget=600, initial_offer=380, refused_airlines=["AirX"],
                   max_proposals=profile.max_proposals),
        BuyerAgent("B4", ZeuthenStrategy(profile.price_step, profile.max_step),
                   max_budget=515, initial_offer=360,
                   max_proposals=profile.max_proposals),
        BuyerAgent("B5", ZeuthenStrategy(profile.price_step, profile.max_step),
                   max_budget=505, initial_offer=350,
                   max_proposals=profile.max_proposals),
    ]


def run_group_comparison(profile, discount_rate=0.08, protocol_name="monotonic"):
    """Compare les négociations individuelles et les négociations en coalition."""
    buyers = create_heterogeneous_buyers(profile)
    service = Service("S1", "SSA", "LYS", "2026-12-10", "AirX", min_price=440)
    list_seller = SellerAgent(
        "Seller-AirX", ZeuthenStrategy(profile.price_step), service, list_price=520,
        max_proposals=profile.max_proposals)

    coalitions = tuple(GreedyCouplage.form_coalitions(
        buyers, list_seller, discount_rate=discount_rate
    ))
    buyers_by_id = {b.agent_id: b for b in buyers}

    # 1. Référence : négociations individuelles.
    ind_completed, ind_contracts, ind_total, ind_seller_gain = 0, 0, 0.0, 0.0
    for b in buyers:
        b_clone = BuyerAgent(
            b.agent_id, ZeuthenStrategy(profile.price_step, profile.max_step),
            b.max_budget, b.initial_offer, refused_airlines=b.refused_airlines,
            max_proposals=profile.max_proposals)
        s_clone = SellerAgent(
            f"ind-{b.agent_id}", ZeuthenStrategy(profile.price_step),
            service, list_seller.list_price, max_proposals=profile.max_proposals)

        inter = _build_interaction(protocol_name, b_clone, s_clone)
        if inter.run() == "deal":
            ind_completed += 1
            ind_contracts += 1
            ind_total += inter.final_price
            ind_seller_gain += s_clone.utility(inter.final_price)

    # 2. Comparaison : négociations par coalitions.
    grp_completed, grp_contracts, grp_total, grp_seller_gain = 0, 0, 0.0, 0.0
    for coalition in coalitions:
        members = [buyers_by_id[aid] for aid in coalition.members]
        qty = len(members)
        strat = ZeuthenStrategy(profile.price_step, profile.max_step)
        if qty == 1:
            negotiator = BuyerAgent(
                members[0].agent_id, strat, members[0].max_budget,
                members[0].initial_offer, refused_airlines=members[0].refused_airlines,
                max_proposals=profile.max_proposals)
        else:
            negotiator = CoalitionBuyerAgent(
                f"Coalition{coalition.members}", members, strat,
                max_proposals=profile.max_proposals)

        eff_price = (list_seller.list_price if qty == 1
                     else discounted_unit_price(list_seller, discount_rate))
        grp_seller = SellerAgent(
            f"grp-{coalition.members}", ZeuthenStrategy(profile.price_step),
            service, eff_price, max_proposals=profile.max_proposals, quantity=qty)

        inter = _build_interaction(protocol_name, negotiator, grp_seller)
        if inter.run() == "deal":
            grp_completed += qty
            grp_contracts += 1
            grp_total += inter.final_price * qty
            grp_seller_gain += grp_seller.utility(inter.final_price)

    return GroupComparison(
        coalitions=coalitions,
        individual=NegotiationMetrics(len(buyers), ind_completed, ind_contracts, ind_total, ind_seller_gain),
        grouped=NegotiationMetrics(len(buyers), grp_completed, grp_contracts, grp_total, grp_seller_gain),
    )


def _build_interaction(protocol_name, buyer, seller):
    """Construit l'interaction correspondant au protocole demandé."""
    if protocol_name == "monotonic":
        return Interaction(buyer, seller)
    elif protocol_name == "rubinstein":
        return RubinsteinInteraction(buyer, seller, buyer_discount=0.85, seller_discount=0.90)
    elif protocol_name == "contract_net":
        return ContractNetInteraction(buyer, [seller])
    raise ValueError(f"Unknown protocol: {protocol_name}")


# ---======================
# VISUALISATION (GRAPHIQUES)
def generate_comparison_charts(filename="comparacao_tp1_sma.png"):
    """Génère et enregistre les graphiques comparatifs en français."""
    # Chaque profil modifie un paramètre de la stratégie de concession.
    profiles = [
        StrategyProfile("Standard\n(pas = 25)", 25, None, 12),
        StrategyProfile("Limite de 10 %\n(12 tours)", 25, 0.10, 12),
        StrategyProfile("Pas fin\n(pas = 5)", 5, None, 12),
        StrategyProfile("Limite de 10 %\n(4 tours)", 25, 0.10, 4),
        StrategyProfile("Limite court\n(5 tours)", 25, None, 5),
    ]

    # Compare les stratégies, les protocoles et plusieurs taux de remise.
    results_by_profile = [run_group_comparison(p, discount_rate=0.08, protocol_name="monotonic") for p in profiles]

    protocols = ["monotonic", "rubinstein", "contract_net"]
    protocol_labels = ["Concession monotone\n(Zeuthen)", "Rubinstein\n(actualisation temporelle)", "Contract Net\n(appel d'offres)"]
    results_by_proto = [run_group_comparison(profiles[0], discount_rate=0.08, protocol_name=pr) for pr in protocols]

    discounts = [0.0, 0.05, 0.10, 0.15]
    results_by_disc = [run_group_comparison(profiles[0], discount_rate=d, protocol_name="monotonic") for d in discounts]

    # Prépare une figure en quatre panneaux pour comparer les résultats.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Analyse comparative : coordination multi-agents (coalitions et protocoles)", fontsize=14, fontweight="bold")

    # Graphique 1 : prix moyen individuel et prix moyen en coalition.
    ax1 = axes[0, 0]
    x = np.arange(len(profiles))
    width = 0.35
    ind_prices = [r.individual.average_price_per_ticket for r in results_by_profile]
    grp_prices = [r.grouped.average_price_per_ticket for r in results_by_profile]

    rects1 = ax1.bar(x - width/2, ind_prices, width, label="Individuel", color="#5B8FF9")
    rects2 = ax1.bar(x + width/2, grp_prices, width, label="En coalition (remise de 8 %)", color="#5AD8A6")
    ax1.set_title("1. Prix moyen payé par billet (EUR)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([p.name for p in profiles], fontsize=9)
    ax1.set_ylabel("Prix moyen (EUR)")
    ax1.set_ylim(400, 540)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.bar_label(rects1, fmt="%.0f", padding=2, fontsize=8)
    ax1.bar_label(rects2, fmt="%.0f", padding=2, fontsize=8)

    # Graphique 2 : proportion d'acheteurs ayant conclu un achat.
    ax2 = axes[0, 1]
    ind_rates = [r.individual.completion_rate * 100 for r in results_by_profile]
    grp_rates = [r.grouped.completion_rate * 100 for r in results_by_profile]

    rects3 = ax2.bar(x - width/2, ind_rates, width, label="Individuel", color="#F6BD16")
    rects4 = ax2.bar(x + width/2, grp_rates, width, label="En coalition", color="#E8684A")
    ax2.set_title("2. Taux de réussite des achats par stratégie (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([p.name for p in profiles], fontsize=9)
    ax2.set_ylabel("Acheteurs servis (%)")
    ax2.set_ylim(0, 115)
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.bar_label(rects3, fmt="%.0f%%", padding=2, fontsize=8)
    ax2.bar_label(rects4, fmt="%.0f%%", padding=2, fontsize=8)

    # Graphique 3 : comparaison des protocoles pour les coalitions.
    ax3 = axes[1, 0]
    x_p = np.arange(len(protocols))
    proto_avg_price = [r.grouped.average_price_per_ticket for r in results_by_proto]
    proto_seller_gain = [r.grouped.seller_gain for r in results_by_proto]

    rects5 = ax3.bar(x_p - width/2, proto_avg_price, width, label="Prix moyen payé (EUR)", color="#6DC8EC")
    rects6 = ax3.bar(x_p + width/2, proto_seller_gain, width, label="Gain total du vendeur (EUR)", color="#9270CA")
    ax3.set_title("3. Effet des protocoles sur les coalitions")
    ax3.set_xticks(x_p)
    ax3.set_xticklabels(protocol_labels, fontsize=9)
    ax3.set_ylabel("Montant (EUR)")
    ax3.set_ylim(0, 560)
    ax3.legend()
    ax3.grid(axis="y", linestyle="--", alpha=0.5)
    ax3.bar_label(rects5, fmt="%.0f", padding=2, fontsize=8)
    ax3.bar_label(rects6, fmt="%.0f", padding=2, fontsize=8)

    # Graphique 4 : évolution des dépenses et des gains selon la remise.
    ax4 = axes[1, 1]
    disc_labels = [f"{int(d*100)}%" for d in discounts]
    tot_buyer_spent = [r.grouped.total_price for r in results_by_disc]
    tot_seller_profit = [r.grouped.seller_gain for r in results_by_disc]

    ax4.plot(disc_labels, tot_buyer_spent, marker="o", linewidth=2.5, label="Dépenses totales des acheteurs (EUR)", color="#5B8FF9")
    ax4.plot(disc_labels, tot_seller_profit, marker="s", linewidth=2.5, label="Gain total du vendeur (EUR)", color="#E8684A")
    ax4.set_title("4. Dépenses et gains selon la remise accordée")
    ax4.set_xlabel("Taux de remise de la coalition")
    ax4.set_ylabel("Montant total (EUR)")
    ax4.legend()
    ax4.grid(True, linestyle="--", alpha=0.5)
    for idx, val in enumerate(tot_buyer_spent):
        ax4.annotate(f"{val:.0f}", (disc_labels[idx], val), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    for idx, val in enumerate(tot_seller_profit):
        ax4.annotate(f"{val:.0f}", (disc_labels[idx], val), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(filename, dpi=150)
    print(f"\n[OK] Graphiques comparatifs enregistrés dans : {filename}")


if __name__ == "__main__":
    # Affiche les résultats des protocoles, puis génère le rapport graphique.
    print("=== COMPARAISON DES PROTOCOLES ET GÉNÉRATION DES GRAPHIQUES ===")
    for proto in ("monotonic", "rubinstein", "contract_net"):
        res = run_group_comparison(StrategyProfile("standard", 25, None, 12), discount_rate=0.08, protocol_name=proto)
        print(f"Protocole : {proto:<13} | Coalitions : {[c.members for c in res.coalitions]} | "
              f"Réussite : {res.grouped.completion_rate:.0%} | Prix moyen : {res.grouped.average_price_per_ticket:.2f} EUR | "
              f"Gain du vendeur : {res.grouped.seller_gain:.2f} EUR")

    generate_comparison_charts("comparation_tp1_sma.png")