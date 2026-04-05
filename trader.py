"""
IMC Prosperity 4 - Round 0 Trading Strategy
============================================

Data Analysis Summary
---------------------
EMERALDS:
  - Bot market maker always quotes 9992 bid / 10008 ask (16-wide spread)
  - Mid price is essentially always 10000 (occasionally 9996/10004 briefly)
  - True fair value = 10000 (hard-coded)
  - Strategy: Inside-spread market making at 9999/10001 with aggressive FV crossing

TOMATOES:
  - Spread averages ~13 wide (bid1 to ask1)
  - Price can trend significantly (~49-pt drop in day-1, oscillating in day-2)
  - Strategy: Order-book mid as real-time FV, market make inside spread,
    heavy position skew to stay flat and avoid runaway directional exposure
"""

from datamodel import OrderDepth, TradingState, Order
from typing import List
import json


class Trader:

    LIMITS = {"EMERALDS": 20, "TOMATOES": 20}

    # EMERALDS hard-coded fair value (confirmed by data: always 10000)
    EMERALD_FV = 10_000

    # TOMATOES market-making half-spread (ticks on each side of FV)
    TOM_HALF_SPREAD = 3

    # Position skew aggressiveness: per unit of position, shift quotes by this
    # Positive position (long) → lower both quotes → incentivise selling
    TOM_SKEW_FACTOR = 0.4

    def run(self, state: TradingState):
        # Restore EMA from previous tick (only used as optional smoothing)
        data: dict = {}
        if state.traderData:
            try:
                data = json.loads(state.traderData)
            except Exception:
                pass

        result = {}
        conversions = 0

        for product, od in state.order_depths.items():
            pos = state.position.get(product, 0)
            limit = self.LIMITS.get(product, 20)

            if product == "EMERALDS":
                result[product] = self._trade_emeralds(od, pos, limit)
            elif product == "TOMATOES":
                orders = self._trade_tomatoes(od, pos, limit)
                result[product] = orders

        return result, conversions, json.dumps(data)

    # ------------------------------------------------------------------
    # EMERALDS
    # ------------------------------------------------------------------
    def _trade_emeralds(
        self, od: OrderDepth, pos: int, limit: int
    ) -> List[Order]:
        """
        Pure market-making around fair value = 10000.

        1. Aggressively take any ask priced strictly below FV
           (buying cheap inventory).
        2. Aggressively take any bid priced strictly above FV
           (selling expensive inventory).
        3. Post passive quotes at FV-1 (bid) and FV+1 (ask) with the
           remaining capacity.  Position skew shifts quotes by 1 tick
           when we're more than 50 % of the position limit loaded.
        """
        fv = self.EMERALD_FV
        orders: List[Order] = []

        buy_cap = limit - pos   # how many more we can buy
        sell_cap = limit + pos  # how many more we can sell

        # --- Step 1: take mispriced asks (buy below FV) ---
        for px in sorted(od.sell_orders):
            if px >= fv or buy_cap <= 0:
                break
            vol = min(-od.sell_orders[px], buy_cap)
            orders.append(Order("EMERALDS", px, vol))
            buy_cap -= vol

        # --- Step 2: take mispriced bids (sell above FV) ---
        for px in sorted(od.buy_orders, reverse=True):
            if px <= fv or sell_cap <= 0:
                break
            vol = min(od.buy_orders[px], sell_cap)
            orders.append(Order("EMERALDS", px, -vol))
            sell_cap -= vol

        # --- Step 3: passive quotes ---
        # Skew by 1 tick when position is more than 50 % loaded
        long_skew = 1 if pos > limit // 2 else 0
        short_skew = 1 if pos < -limit // 2 else 0

        our_bid = fv - 1 - long_skew   # lower bid if we're already long
        our_ask = fv + 1 + short_skew  # raise ask if we're already short

        if buy_cap > 0:
            orders.append(Order("EMERALDS", our_bid, buy_cap))
        if sell_cap > 0:
            orders.append(Order("EMERALDS", our_ask, -sell_cap))

        return orders

    # ------------------------------------------------------------------
    # TOMATOES
    # ------------------------------------------------------------------
    def _trade_tomatoes(
        self, od: OrderDepth, pos: int, limit: int
    ) -> List[Order]:
        """
        Market-making with real-time order-book mid as fair value.

        Using order-book mid (not a lagging EMA) as FV keeps quotes aligned
        with the actual market even when price is trending.

        Reservation price (= FV adjusted for position) formula:
            reservation = mid - skew_factor * position
        We then quote:
            bid = reservation - half_spread
            ask = reservation + half_spread

        When long (pos > 0): reservation < mid → quotes shift down →
          ask becomes more competitive, bid becomes more conservative.
        When short (pos < 0): quotes shift up → bid more competitive.

        Additionally, we take any existing orders priced better than our
        reservation price (aggressive taking at no-regret prices).
        """
        orders: List[Order] = []

        if not od.buy_orders or not od.sell_orders:
            return orders

        best_bid = max(od.buy_orders)
        best_ask = min(od.sell_orders)
        mid = (best_bid + best_ask) / 2.0

        # Reservation price shifts quotes based on current position
        reservation = mid - self.TOM_SKEW_FACTOR * pos
        half = self.TOM_HALF_SPREAD

        our_bid = round(reservation - half)
        our_ask = round(reservation + half)

        buy_cap = limit - pos
        sell_cap = limit + pos

        # --- Take aggressively: fill any ask below our reservation price ---
        # (buying below reservation is always a good deal given our inventory)
        for px in sorted(od.sell_orders):
            if px >= reservation or buy_cap <= 0:
                break
            vol = min(-od.sell_orders[px], buy_cap)
            orders.append(Order("TOMATOES", px, vol))
            buy_cap -= vol

        # --- Take aggressively: fill any bid above our reservation price ---
        for px in sorted(od.buy_orders, reverse=True):
            if px <= reservation or sell_cap <= 0:
                break
            vol = min(od.buy_orders[px], sell_cap)
            orders.append(Order("TOMATOES", px, -vol))
            sell_cap -= vol

        # --- Post passive quotes inside the spread ---
        # Only post if we won't cross the existing best prices
        if buy_cap > 0 and our_bid < best_ask:
            orders.append(Order("TOMATOES", our_bid, buy_cap))

        if sell_cap > 0 and our_ask > best_bid:
            orders.append(Order("TOMATOES", our_ask, -sell_cap))

        return orders
