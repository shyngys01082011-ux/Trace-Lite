"""Правила поиска подозрительных операций. Веса и пороги заданы здесь."""
import pandas as pd
import networkx as nx

COLS = ["transaction_id", "timestamp", "sender_account", "receiver_account",
        "amount", "channel", "city", "sender_account_age_days"]
H = pd.Timedelta("1h")

def load(file):
    df = pd.read_csv(file)
    miss = [c for c in COLS if c not in df.columns]
    if miss:
        raise ValueError("В файле нет колонок: " + ", ".join(miss))
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["sender_account_age_days"] = pd.to_numeric(df["sender_account_age_days"], errors="coerce")
    bad = df[COLS].isna().any(axis=1) | (df["amount"] <= 0)
    if bad.all():
        raise ValueError("Нет ни одной корректной строки")
    return df[~bad].sort_values("timestamp").reset_index(drop=True), int(bad.sum())

def analyze(df):
    hits = {i: {} for i in df.index}          # операция -> {причина: баллы}
    def add(i, pts, text):
        hits[i][text] = max(pts, hits[i].get(text, 0))
    median = df.groupby("sender_account").amount.median()
    by_sender = {a: g for a, g in df.groupby("sender_account")}

    # 1. Транзит: крупная сумма пришла и за час ушла дальше
    links = {}
    for i, t in df[df.amount >= 100000].iterrows():
        g = by_sender.get(t.receiver_account)
        if g is None:
            continue
        out = g[(g.timestamp > t.timestamp) & (g.timestamp <= t.timestamp + H)]
        share = out.amount.sum() / t.amount
        if 0.7 <= share <= 1.05:
            text = f"транзит: {t.receiver_account} за час переслал дальше {share:.0%} полученной суммы"
            for j in [i, *out.index]:
                add(j, 75, text)
            for j in out.index:
                links.setdefault(i, []).append(j)

    # 2. СВОЙ ПРИЗНАК «лесенка комиссий»: 3+ перевода подряд, каждый посредник оставляет себе 1-10%
    g = nx.DiGraph()
    for i, js in links.items():
        for j in js:
            if 0.90 <= df.amount[j] / df.amount[i] < 0.99:
                g.add_edge(i, j)
    for comp in nx.weakly_connected_components(g):
        sub = g.subgraph(comp)
        if nx.dag_longest_path_length(sub) >= 2:
            for i in comp:
                add(i, 90, f"лесенка комиссий: цепочка из {len(comp)} переводов, на каждом шаге удерживается 1–10%")

    for acc, s in by_sender.items():
        # 3. Серия крупных переводов разным получателям за час
        big = s[s.amount >= 100000]
        for _, t in big.iterrows():
            w = big[(big.timestamp >= t.timestamp) & (big.timestamp <= t.timestamp + H)]
            if len(w) >= 4 and w.receiver_account.nunique() >= 4:
                for j in w.index:
                    add(j, 85, f"серия: {len(w)} крупных переводов разным получателям за час")
        # 4. Дробление: суммы чуть ниже круглого порога одному получателю
        for th in (50000, 100000, 200000, 500000):
            for rec, n in s[s.amount.between(th * .97, th - 1)].groupby("receiver_account"):
                for _, t in n.iterrows():
                    w = n[(n.timestamp >= t.timestamp) & (n.timestamp <= t.timestamp + 6 * H)]
                    if len(w) >= 3:
                        for j in w.index:
                            add(j, 80, f"дробление: {len(w)} перевода(ов) чуть ниже {th:,} ₸ на {rec} за 6 часов".replace(",", " "))

    # 5. Сбор от разных отправителей; выше риск, если деньги сразу уходят дальше
    for rec, inc in df.groupby("receiver_account"):
        for _, t in inc.iterrows():
            w = inc[(inc.timestamp >= t.timestamp) & (inc.timestamp <= t.timestamp + 6 * H)]
            n = w.sender_account.nunique()
            s = by_sender.get(rec)
            if n < 4:
                continue
            out = s[(s.timestamp > w.timestamp.iloc[2]) & (s.timestamp <= w.timestamp.max() + 6 * H)
                    & (s.amount >= .7 * w.amount.sum())] if s is not None else df.iloc[:0]
            if len(out):
                for j in [*w.index, *out.index]:
                    add(j, 80, f"сбор и вывод: {rec} получил деньги от {n} счетов и сразу отправил крупную сумму")
            else:
                for j in w.index:
                    if not any(r.startswith("много отправителей") for r in hits[j]):
                        add(j, 45, f"много отправителей: {n} разных счетов перевели на {rec} за 6 часов")

    # Слабые признаки: сами по себе не дают высокий риск
    for i, t in df.iterrows():
        weak = {}
        ratio = t.amount / median[t.sender_account]
        if ratio >= 8 and t.amount >= 100000:
            weak[f"сумма в {ratio:.0f} раз выше обычной для счёта"] = 45
        if t.timestamp.hour < 5:
            weak[f"перевод ночью, в {t.timestamp:%H:%M}"] = 15
        if t.sender_account_age_days < 30 and t.amount >= 100000:
            weak[f"счёту всего {int(t.sender_account_age_days)} дн."] = 15
        base = max(hits[i].values(), default=0)
        total = min(100, base + 5 * bool(weak)) if base >= 70 else min(65, base + sum(weak.values()))
        reasons = sorted({**weak, **hits[i]}.items(), key=lambda x: -x[1])[:3]
        df.loc[i, "risk_score"] = int(total) if total else 3
        df.loc[i, "reasons"] = "; ".join(r for r, _ in reasons) or "признаков риска не найдено"
    df["risk_score"] = df.risk_score.astype(int)
    df["level"] = df.risk_score.map(level)
    return df

def level(s):
    return "высокий" if s >= 70 else "средний" if s >= 40 else "низкий"

def accounts(df):
    rows = []
    for a in sorted(set(df.sender_account) | set(df.receiver_account)):
        t = df[(df.sender_account == a) | (df.receiver_account == a)].sort_values("risk_score", ascending=False)
        score, top = int(t.risk_score.iloc[0]), t.iloc[0]
        rows.append((a, score, level(score), int((t.risk_score >= 70).sum()), top.reasons))
    return pd.DataFrame(rows, columns=["account", "risk_score", "level", "high_ops", "reasons"]
                        ).sort_values(["risk_score", "high_ops"], ascending=False)

def chains(df):
    """Самые длинные цепочки среди высокорисковых переводов (по времени)."""
    hi = df[df.risk_score >= 70]
    g = nx.DiGraph()
    for i, a in hi.iterrows():
        nxt = hi[(hi.sender_account == a.receiver_account) & (hi.timestamp > a.timestamp)
                 & (hi.timestamp <= a.timestamp + H)]
        g.add_node(i)
        g.add_edges_from((i, j) for j in nxt.index)
    out = []
    for comp in nx.weakly_connected_components(g):
        p = nx.dag_longest_path(g.subgraph(comp))
        if len(p) >= 2:
            out.append([df.sender_account[p[0]]] + [df.receiver_account[i] for i in p])
    return sorted(out, key=len, reverse=True)
