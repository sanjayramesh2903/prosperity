"""
IMC Prosperity 4 - Backtester
==============================

Uses both:
  - prices_round_0_day_X.csv  : order-book snapshots to simulate active taking
  - trades_round_0_day_X.csv  : actual trades to simulate passive market-making fills

Passive fill logic:
  If a market trade happens at price P and we have a posted bid >= P,
  we fill at our bid price (we had better priority → we intercept).
  Similarly, if a trade is at price P and we have a posted ask <= P,
  we fill at our ask price.
"""

import csv
import json
import types
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Minimal datamodel shim
# ---------------------------------------------------------------------------

@dataclass
class Order:
    symbol: str
    price: int
    quantity: int   # positive = buy, negative = sell


@dataclass
class OrderDepth:
    buy_orders: Dict[int, int] = field(default_factory=dict)    # price -> +qty
    sell_orders: Dict[int, int] = field(default_factory=dict)   # price -> -qty


@dataclass
class TradingState:
    timestamp: int
    order_depths: Dict[str, OrderDepth]
    position: Dict[str, int]
    traderData: str = ""
    own_trades: dict = field(default_factory=dict)
    market_trades: dict = field(default_factory=dict)
    observations: dict = field(default_factory=dict)
    listings: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_prices(filepath: str) -> Dict[int, Dict[str, OrderDepth]]:
    data: Dict[int, Dict[str, OrderDepth]] = defaultdict(dict)
    with open(filepath) as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            ts = int(row["timestamp"])
            product = row["product"]
            od = OrderDepth()
            for i in range(1, 4):
                bp, bv = row.get(f"bid_price_{i}"), row.get(f"bid_volume_{i}")
                ap, av = row.get(f"ask_price_{i}"), row.get(f"ask_volume_{i}")
                if bp and bv:
                    od.buy_orders[int(bp)] = int(bv)
                if ap and av:
                    od.sell_orders[int(ap)] = -int(av)
            data[ts][product] = od
    return data


def load_trades(filepath: str) -> Dict[int, List[Tuple[str, float, int]]]:
    """Returns {timestamp: [(symbol, price, qty), ...]}"""
    data: Dict[int, List] = defaultdict(list)
    with open(filepath) as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            ts = int(row["timestamp"])
            data[ts].append((row["symbol"], float(row["price"]), int(row["quantity"])))
    return data


# ---------------------------------------------------------------------------
# Matching engine helpers
# ---------------------------------------------------------------------------

def match_active(
    orders: List[Order],
    od: OrderDepth,
    positions: Dict[str, int],
    cash: Dict[str, float],
    limits: Dict[str, int],
):
    """Fill our orders immediately if they cross the current order book."""
    for order in orders:
        product = order.symbol
        qty = order.quantity
        px = order.price
        limit = limits.get(product, 20)

        if qty > 0:  # we want to BUY at px → can cross ask_orders at px or below
            for ask_px in sorted(od.sell_orders):
                if ask_px > px or qty <= 0:
                    break
                max_buy = limit - positions[product]
                fill = min(qty, -od.sell_orders[ask_px], max(0, max_buy))
                if fill <= 0:
                    break
                positions[product] += fill
                cash[product] -= fill * ask_px
                qty -= fill

        else:  # we want to SELL at px → can cross bid_orders at px or above
            qty = abs(qty)
            for bid_px in sorted(od.buy_orders, reverse=True):
                if bid_px < px or qty <= 0:
                    break
                max_sell = limit + positions[product]
                fill = min(qty, od.buy_orders[bid_px], max(0, max_sell))
                if fill <= 0:
                    break
                positions[product] -= fill
                cash[product] += fill * bid_px
                qty -= fill


def match_passive(
    our_bids: Dict[str, Tuple[int, int]],   # product -> (price, remaining_qty)
    our_asks: Dict[str, Tuple[int, int]],
    market_trades: List[Tuple[str, float, int]],
    positions: Dict[str, int],
    cash: Dict[str, float],
    limits: Dict[str, int],
    fills_log: list,
):
    """
    Simulate passive fills from market trade flow.

    When a market trade happens at price P:
      - If we have a bid >= P: we would have priority; fill at our bid price.
      - If we have an ask <= P: we would have priority; fill at our ask price.
    """
    for (symbol, trade_px, trade_qty) in market_trades:
        limit = limits.get(symbol, 20)

        if symbol in our_bids:
            bid_px, bid_qty = our_bids[symbol]
            if bid_px >= trade_px and bid_qty > 0:
                max_buy = limit - positions[symbol]
                fill = min(bid_qty, trade_qty, max(0, max_buy))
                if fill > 0:
                    positions[symbol] += fill
                    cash[symbol] -= fill * bid_px   # pay our quoted price
                    our_bids[symbol] = (bid_px, bid_qty - fill)
                    fills_log.append(
                        f"BUY  {symbol:>10} {fill:>4} @ {bid_px} "
                        f"(market traded @ {trade_px})"
                    )

        if symbol in our_asks:
            ask_px, ask_qty = our_asks[symbol]
            if ask_px <= trade_px and ask_qty > 0:
                max_sell = limit + positions[symbol]
                fill = min(ask_qty, trade_qty, max(0, max_sell))
                if fill > 0:
                    positions[symbol] -= fill
                    cash[symbol] += fill * ask_px   # receive our quoted price
                    our_asks[symbol] = (ask_px, ask_qty - fill)
                    fills_log.append(
                        f"SELL {symbol:>10} {fill:>4} @ {ask_px} "
                        f"(market traded @ {trade_px})"
                    )


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------

def simulate(price_file: str, trade_file: str, trader, limits: Dict[str, int]):
    print(f"\n{'='*60}")
    print(f"Backtesting: {price_file}")
    print(f"{'='*60}")

    price_data = load_prices(price_file)
    trade_data = load_trades(trade_file)
    timestamps = sorted(price_data.keys())

    positions: Dict[str, int] = defaultdict(int)
    cash: Dict[str, float] = defaultdict(float)
    trader_data = ""
    total_fills: List[str] = []
    num_fills = 0

    for ts in timestamps:
        od_map = price_data[ts]

        state = TradingState(
            timestamp=ts,
            order_depths=od_map,
            position=dict(positions),
            traderData=trader_data,
        )

        result, conversions, trader_data = trader.run(state)

        # ---- 1. Active takes against current order book ----
        for product, orders in result.items():
            if product in od_map:
                match_active(orders, od_map[product], positions, cash, limits)

        # ---- 2. Build posted-quote state for passive matching ----
        # Collect the best bid and ask we're quoting at this timestamp
        our_bids: Dict[str, Tuple[int, int]] = {}
        our_asks: Dict[str, Tuple[int, int]] = {}

        for product, orders in result.items():
            for order in orders:
                qty = order.quantity
                if qty > 0:
                    # Take the highest (most competitive) bid
                    if product not in our_bids or order.price > our_bids[product][0]:
                        our_bids[product] = (order.price, qty)
                else:
                    # Take the lowest (most competitive) ask
                    if product not in our_asks or order.price < our_asks[product][0]:
                        our_asks[product] = (order.price, abs(qty))

        # ---- 3. Passive fills from trades between this and next timestamp ----
        fills_log: List[str] = []
        market_trades = trade_data.get(ts, [])
        if market_trades:
            match_passive(our_bids, our_asks, market_trades,
                          positions, cash, limits, fills_log)
        total_fills.extend(fills_log)
        num_fills += len(fills_log)

    # ---- Final P&L ----
    last_ts = timestamps[-1]
    last_od = price_data[last_ts]

    print(f"\n{'Product':<12} {'Final Pos':>10} {'Cash':>14} {'Mark PnL':>12}")
    total_pnl = 0.0
    for product in sorted(set(list(positions.keys()) + list(last_od.keys()))):
        od = last_od.get(product, OrderDepth())
        if od.buy_orders and od.sell_orders:
            mid = (max(od.buy_orders) + min(od.sell_orders)) / 2.0
        else:
            mid = 0.0
        final_pnl = cash[product] + positions[product] * mid
        total_pnl += final_pnl
        print(f"{product:<12} {positions[product]:>10} {cash[product]:>14.1f} "
              f"{final_pnl:>12.1f}")
    print(f"{'TOTAL':<12} {'':>10} {'':>14} {total_pnl:>12.1f}")
    print(f"\nTotal passive fills: {num_fills}")

    if total_fills:
        print("\nSample fills (first 20):")
        for line in total_fills[:20]:
            print(f"  {line}")

    return total_pnl


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Inject datamodel stub so trader.py can import it
    stub = types.ModuleType("datamodel")
    stub.Order = Order
    stub.OrderDepth = OrderDepth
    stub.TradingState = TradingState
    stub.UserId = str
    sys.modules["datamodel"] = stub

    sys.path.insert(0, ".")
    from trader import Trader  # noqa: E402

    t = Trader()
    limits = {"EMERALDS": 20, "TOMATOES": 20}

    pnl1 = simulate(
        "prices_round_0_day_-1.csv", "trades_round_0_day_-1.csv", t, limits
    )
    pnl2 = simulate(
        "prices_round_0_day_-2.csv", "trades_round_0_day_-2.csv", t, limits
    )

    print(f"\n{'='*60}")
    print(f"COMBINED PnL (both days): {pnl1 + pnl2:.1f}")
    print(f"{'='*60}")
