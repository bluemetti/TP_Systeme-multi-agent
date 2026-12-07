buyer_budget = 800
buyer_offer = buyer_budget/2

seller_offer = 600
seller_min_price = seller_offer * 0.75

step = 25

acordo = 0

while buyer_offer < seller_offer and buyer_offer < buyer_budget:
    buyer_offer = min(buyer_offer + step, buyer_budget)
    seller_offer = max(seller_offer-step, seller_min_price)
    if buyer_offer >= seller_offer:
        acordo = 1
        break

if acordo:
    print("deal made in:", seller_offer)
else:
    print("no deal")
