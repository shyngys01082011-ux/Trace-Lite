import networkx as nx
import plotly.graph_objects as go
import streamlit as st
from detector import load, analyze, accounts, chains

st.set_page_config(page_title="TRACE Lite", layout="wide")
st.title("TRACE Lite — помощник аналитика")
st.warning("Риск-скор — это подсказка, где проверить внимательнее, а не обвинение. Решение принимает человек.")

file = st.file_uploader("CSV с транзакциями", type="csv")
demo = st.checkbox("Использовать демо-файл", value=file is None)
if not file and not demo:
    st.stop()

@st.cache_data
def run(source):
    df, bad = load(source)
    return analyze(df), bad

try:
    df, bad = run(file if file else "transactions.csv")
except Exception as e:
    st.error(f"Не удалось прочитать файл: {e}")
    st.stop()
if bad:
    st.info(f"Пропущено строк с ошибками: {bad}")

acc = accounts(df)
c = st.columns(4)
c[0].metric("Операций", len(df))
c[1].metric("Счетов", len(acc))
c[2].metric("Общая сумма, ₸", f"{df.amount.sum():,.0f}".replace(",", " "))
c[3].metric("Высокий риск", int((df.risk_score >= 70).sum()))

t1, t2, t3 = st.tabs(["Данные", "Риски", "Граф"])
with t1:
    st.dataframe(df.drop(columns=["risk_score", "reasons", "level"]), use_container_width=True)

with t2:
    st.subheader("Счета: с чего начать проверку")
    st.dataframe(acc[acc.risk_score >= 40], use_container_width=True, hide_index=True)
    st.subheader("Операции по убыванию риска")
    low = st.slider("Показывать от риска", 0, 100, 40)
    view = df[df.risk_score >= low].sort_values("risk_score", ascending=False)
    st.dataframe(view[["transaction_id", "risk_score", "level", "reasons", "timestamp",
                       "sender_account", "receiver_account", "amount"]],
                 use_container_width=True, hide_index=True)
    st.download_button("Скачать results.csv",
                       df.sort_values("transaction_id")[["transaction_id", "risk_score"]].to_csv(index=False),
                       "results.csv")

with t3:
    found = chains(df)
    st.subheader(f"Найдено цепочек посредников: {len(found)}")
    for ch in found[:8]:
        st.write(" → ".join(ch))
    a = st.selectbox("Счёт для разбора", acc.account,
                     index=list(acc.account).index(found[0][1]) if found else 0)
    steps = st.radio("Соседи на сколько шагов", [1, 2], horizontal=True)
    only = st.checkbox("Только переводы со средним и высоким риском", True)
    base = df[df.risk_score >= 40] if only else df
    g = nx.from_pandas_edgelist(base, "sender_account", "receiver_account",
                                create_using=nx.DiGraph)
    if a not in g:
        st.info("У этого счёта нет таких переводов.")
    else:
        sub = nx.ego_graph(g, a, radius=steps, undirected=True)
        pos = nx.spring_layout(sub, seed=1, k=1.2)
        score = dict(zip(acc.account, acc.risk_score))
        fig = go.Figure()
        ex, ey = [], []
        for u, v in sub.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            ops = base[(base.sender_account == u) & (base.receiver_account == v)]
            color = "crimson" if ops.risk_score.max() >= 70 else "gray"
            fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x",
                               ayref="y", showarrow=True, arrowhead=3, arrowcolor=color,
                               standoff=10, text="")
            ex.append((x0 + x1) / 2)
            ey.append((y0 + y1) / 2)
        hover = [f"{u} → {v}: " + ", ".join(f"{x:,.0f} ₸" for x in
                 base[(base.sender_account == u) & (base.receiver_account == v)].amount)
                 for u, v in sub.edges()]
        fig.add_scatter(x=ex, y=ey, mode="markers", marker=dict(size=8, color="lightgray"),
                        hovertext=hover, hoverinfo="text")
        nodes = list(sub.nodes)
        fig.add_scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
                        mode="markers+text", text=nodes, textposition="top center",
                        hovertext=[f"{n}: риск {score[n]}" for n in nodes], hoverinfo="text",
                        marker=dict(size=[30 if n == a else 18 for n in nodes],
                                    color=["crimson" if score[n] >= 70 else "orange" if score[n] >= 40
                                           else "seagreen" for n in nodes]))
        fig.update_layout(showlegend=False, height=600, xaxis_visible=False, yaxis_visible=False)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Красный — высокий риск, оранжевый — средний, зелёный — низкий. "
                   "Стрелка показывает направление денег. Крупный круг — выбранный счёт.")
    st.dataframe(df[(df.sender_account == a) | (df.receiver_account == a)]
                 .sort_values("timestamp"), use_container_width=True, hide_index=True)
    if st.button("Отметить для проверки"):
        st.session_state.setdefault("marked", set()).add(a)
    if st.session_state.get("marked"):
        st.write("На проверке: " + ", ".join(sorted(st.session_state["marked"])))
