#!/usr/bin/env python3
"""股票基本面+技术面分析工具

用法:
    python stock_analyzer.py 005930
    python stock_analyzer.py 600519
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import yfinance as yf
from tabulate import tabulate


@dataclass
class MarketSymbol:
    raw_code: str
    market: str
    symbol: str


def detect_market_candidates(code: str) -> list[MarketSymbol]:
    """根据输入代码生成候选交易所代码。"""
    code = code.strip()
    if not code.isdigit() or len(code) != 6:
        raise ValueError("请输入6位数字股票代码，例如 005930 或 600519")

    candidates: list[MarketSymbol] = []

    # 韩国股票：优先尝试 .KS 和 .KQ
    candidates.append(MarketSymbol(code, "韩国(KRX)", f"{code}.KS"))
    candidates.append(MarketSymbol(code, "韩国(KOSDAQ)", f"{code}.KQ"))

    # 中国A股
    if code.startswith(("600", "601", "603", "688")):
        candidates.append(MarketSymbol(code, "中国A股(上交所)", f"{code}.SS"))
    elif code.startswith(("000", "002", "300", "301")):
        candidates.append(MarketSymbol(code, "中国A股(深交所)", f"{code}.SZ"))

    return candidates


def try_fetch_ticker(candidates: list[MarketSymbol]) -> tuple[MarketSymbol, yf.Ticker]:
    """按候选顺序查找可用 ticker。"""
    for c in candidates:
        tk = yf.Ticker(c.symbol)
        info = tk.fast_info
        # fast_info 中 last_price 可用时，说明代码可拉取
        last_price = getattr(info, "last_price", None)
        if last_price is not None:
            return c, tk

        # 回退：通过 5d 历史行情判断是否可用
        hist = tk.history(period="5d", auto_adjust=False)
        if not hist.empty:
            return c, tk

    tried = ", ".join(x.symbol for x in candidates)
    raise ValueError(f"无法识别股票代码，已尝试: {tried}")


def pct_change(new: float, old: float) -> Optional[float]:
    if old in (None, 0) or pd.isna(old):
        return None
    return (new - old) / old * 100


def safe_float(v) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def format_pct(v: Optional[float]) -> str:
    if v is None or pd.isna(v):
        return "N/A"
    return f"{v:+.2f}%"


def format_num(v: Optional[float], digits: int = 2) -> str:
    if v is None or pd.isna(v):
        return "N/A"
    return f"{v:,.{digits}f}"


def get_fundamental_metrics(ticker: yf.Ticker) -> dict:
    info = ticker.info or {}

    # 价格、涨跌、成交量优先从历史行情计算，减少 info 缺失影响
    hist_5d = ticker.history(period="5d", auto_adjust=False)
    if hist_5d.empty:
        raise ValueError("无法获取历史行情数据")

    latest = hist_5d.iloc[-1]
    prev = hist_5d.iloc[-2] if len(hist_5d) >= 2 else latest

    current_price = safe_float(latest["Close"])
    prev_close = safe_float(prev["Close"])
    day_chg = pct_change(current_price, prev_close) if current_price is not None else None
    volume = safe_float(latest["Volume"])

    # 基本面字段（不同市场可用性不同）
    pe = safe_float(info.get("trailingPE") or info.get("forwardPE"))
    pb = safe_float(info.get("priceToBook"))
    roe = safe_float(info.get("returnOnEquity"))
    rev_growth = safe_float(info.get("revenueGrowth"))
    profit_growth = safe_float(info.get("earningsGrowth"))
    debt_to_equity = safe_float(info.get("debtToEquity"))

    metrics = {
        "name": info.get("shortName") or info.get("longName") or ticker.ticker,
        "currency": info.get("currency") or "N/A",
        "current_price": current_price,
        "day_change_pct": day_chg,
        "volume": volume,
        "pe": pe,
        "pb": pb,
        "roe": roe * 100 if roe is not None and abs(roe) < 10 else roe,
        "revenue_growth": rev_growth * 100 if rev_growth is not None and abs(rev_growth) < 10 else rev_growth,
        "profit_growth": profit_growth * 100 if profit_growth is not None and abs(profit_growth) < 10 else profit_growth,
        "debt_ratio": debt_to_equity,  # yfinance常见为债务/权益(%)
    }
    return metrics


def get_technical_metrics(ticker: yf.Ticker) -> dict:
    hist = ticker.history(period="1y", auto_adjust=False)
    if hist.empty:
        raise ValueError("无法获取技术分析所需历史数据")

    close = hist["Close"].copy()
    ma5 = close.rolling(5).mean().iloc[-1]
    ma20 = close.rolling(20).mean().iloc[-1]
    ma60 = close.rolling(60).mean().iloc[-1]
    current = close.iloc[-1]

    ret_1m = pct_change(current, close.iloc[-22]) if len(close) > 22 else None
    ret_3m = pct_change(current, close.iloc[-66]) if len(close) > 66 else None
    ret_6m = pct_change(current, close.iloc[-132]) if len(close) > 132 else None

    above_ma5 = current > ma5 if pd.notna(ma5) else None
    above_ma20 = current > ma20 if pd.notna(ma20) else None
    above_ma60 = current > ma60 if pd.notna(ma60) else None

    # 趋势判定
    trend = "震荡"
    if pd.notna(ma5) and pd.notna(ma20) and pd.notna(ma60):
        if current > ma5 > ma20 > ma60:
            trend = "上涨"
        elif current < ma5 < ma20 < ma60:
            trend = "下跌"

    return {
        "ma5": safe_float(ma5),
        "ma20": safe_float(ma20),
        "ma60": safe_float(ma60),
        "above_ma5": above_ma5,
        "above_ma20": above_ma20,
        "above_ma60": above_ma60,
        "ret_1m": ret_1m,
        "ret_3m": ret_3m,
        "ret_6m": ret_6m,
        "trend": trend,
    }


def bool_to_text(v: Optional[bool]) -> str:
    if v is None:
        return "N/A"
    return "是" if v else "否"


def build_analysis_text(funda: dict, tech: dict) -> list[list[str]]:
    # 基本面评价
    quality_tags = []
    if funda["roe"] is not None:
        if funda["roe"] >= 15:
            quality_tags.append("ROE较高")
        elif funda["roe"] < 8:
            quality_tags.append("ROE偏低")
    if funda["revenue_growth"] is not None:
        quality_tags.append("营收增长" + ("良好" if funda["revenue_growth"] > 10 else "一般/偏弱"))
    if funda["profit_growth"] is not None:
        quality_tags.append("利润增长" + ("良好" if funda["profit_growth"] > 10 else "一般/偏弱"))
    if funda["debt_ratio"] is not None:
        quality_tags.append("杠杆" + ("较高" if funda["debt_ratio"] > 150 else "可控"))
    fundamental_comment = "；".join(quality_tags) if quality_tags else "基本面数据不完整，建议结合财报核实。"

    # 估值评价
    valuation = "估值信息不足"
    pe = funda["pe"]
    pb = funda["pb"]
    if pe is not None and pb is not None:
        if pe < 15 and pb < 2:
            valuation = "估值相对偏低（需确认行业景气）"
        elif pe > 35 or pb > 5:
            valuation = "估值偏高，需警惕回撤"
        else:
            valuation = "估值处于中性区间"

    # 当日涨跌原因框架（模板）
    reason_frame = "建议从：①行业/指数联动 ②公司公告/业绩预告 ③资金面(成交量/北向资金) ④消息面(政策/汇率) 四方面排查。"

    trend_view = f"短期趋势判定为【{tech['trend']}】；价格站上MA5/20/60分别为 {bool_to_text(tech['above_ma5'])}/{bool_to_text(tech['above_ma20'])}/{bool_to_text(tech['above_ma60'])}。"

    risk = "关注财报不及预期、估值波动、市场系统性风险及流动性变化。"

    return [
        ["基本面评价", fundamental_comment],
        ["估值评价", valuation],
        ["当日涨跌原因分析框架", reason_frame],
        ["后续趋势判断", trend_view],
        ["风险提醒", risk],
        ["免责声明", "仅供参考，不构成投资建议"],
    ]


def render_report(market_symbol: MarketSymbol, funda: dict, tech: dict) -> str:
    summary_rows = [
        ["输入代码", market_symbol.raw_code],
        ["识别市场", market_symbol.market],
        ["Yahoo代码", market_symbol.symbol],
        ["股票名称", funda["name"]],
        ["当前价格", f"{format_num(funda['current_price'])} {funda['currency']}"],
        ["当日涨跌幅", format_pct(funda["day_change_pct"])],
        ["成交量", format_num(funda["volume"], 0)],
        ["PE(市盈率)", format_num(funda["pe"])],
        ["PB(市净率)", format_num(funda["pb"])],
        ["ROE", format_pct(funda["roe"])],
        ["营收增长", format_pct(funda["revenue_growth"])],
        ["净利润增长", format_pct(funda["profit_growth"])],
        ["负债率(债务/权益)", format_num(funda["debt_ratio"])],
        ["近1个月涨跌幅", format_pct(tech["ret_1m"])],
        ["近3个月涨跌幅", format_pct(tech["ret_3m"])],
        ["近6个月涨跌幅", format_pct(tech["ret_6m"])],
        ["MA5", format_num(tech["ma5"])],
        ["MA20", format_num(tech["ma20"])],
        ["MA60", format_num(tech["ma60"])],
        ["站上MA5", bool_to_text(tech["above_ma5"])],
        ["站上MA20", bool_to_text(tech["above_ma20"])],
        ["站上MA60", bool_to_text(tech["above_ma60"])],
        ["短期趋势", tech["trend"]],
    ]

    analysis_rows = build_analysis_text(funda, tech)

    header = "\n=== 股票基本面 + 技术面分析报告 ===\n"
    t1 = tabulate(summary_rows, headers=["指标", "数据"], tablefmt="github", stralign="left")
    t2 = tabulate(analysis_rows, headers=["分析维度", "结论"], tablefmt="github", stralign="left")
    return f"{header}\n{t1}\n\n{t2}\n"


def analyze_stock(code: str) -> str:
    candidates = detect_market_candidates(code)
    market_symbol, ticker = try_fetch_ticker(candidates)
    funda = get_fundamental_metrics(ticker)
    tech = get_technical_metrics(ticker)
    return render_report(market_symbol, funda, tech)


def main() -> None:
    parser = argparse.ArgumentParser(description="输入股票代码，输出基本面+技术面分析报告")
    parser.add_argument("code", help="6位股票代码，例如 005930 或 600519")
    args = parser.parse_args()

    try:
        report = analyze_stock(args.code)
        print(report)
    except Exception as e:
        print(f"分析失败: {e}")


if __name__ == "__main__":
    main()
