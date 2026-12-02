import pickle
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt


st.set_page_config(page_title="АвтоЭксперт56.рф", layout="wide")
st.title("АвтоЭксперт56.рф — оценка стоимости автомобиля")

st.markdown("""
**Дорого покупаем. Выгодно продаём.**

Автомобили по всему Восточному Оренбуржью! Работаем с Орском,
Новотроицком, Гаем, Ясным, Кувандыком и ближайшими населёнными пунктами.

Хотите продать автомобиль — оценим по рынку, предложим адекватную
цену и поможем быстро найти покупателя. Ищете машину — подберём
достойный вариант под ваш бюджет. Без лишней волокиты и бесконечных ожиданий.

**Не знаете, сколько стоит ваш автомобиль?** Воспользуйтесь нашим
онлайн-оценщиком. Укажите основные характеристики и получите ориентир
по стоимости. Итоговая цена зависит от состояния, комплектации и истории автомобиля.

📍 **Главный офис:** г. Орск, ж.д вокзал, напротив шашлычной У дяди Саши
""")

with open("model.pkl", "rb") as f:
    bundle = pickle.load(f)
model = bundle["model"]
feature_cols = bundle["feature_columns"]
medians = bundle["median_train"]

numerical = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
categorical = ["fuel", "seller_type", "transmission", "owner"]

def to_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        df[col] = pd.to_numeric(df[col].replace(r"[^0-9.]", "", regex=True), errors="coerce")
    for col in numerical:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(medians[col])
    df = pd.get_dummies(df, columns=categorical, drop_first=True, dtype=int)
    return df.reindex(columns=feature_cols, fill_value=0)

@st.cache_data
def load_train():
    url = ("https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv")
    df = pd.read_csv(url)
    for col in ["mileage", "engine", "max_power"]:
        df[col] = pd.to_numeric(df[col].replace(r"[^0-9.]", "", regex=True), errors="coerce")
    return df

tab_eda, tab_pred, tab_coef = st.tabs(["Обзор рынка", "Оценка автомобиля", "Факторы стоимости"])

with tab_eda:
    df = load_train()

    st.write("**Зависимость цены от характеристик автомобиля**")

    numeric_features = {
        "Пробег, км": "km_driven",
        "Год выпуска": "year",
        "Мощность, л.с.": "max_power",
        "Объём двигателя, см³": "engine",
        "Расход топлива": "mileage",
        "Количество мест": "seats",
        "Цена": "selling_price"
    }

    col1, col2 = st.columns(2)

    with col1:
        x_label = st.selectbox(
            "Ось X",
            list(numeric_features.keys()),
            index=0
        )

    with col2:
        y_label = st.selectbox(
            "Ось Y",
            list(numeric_features.keys()),
            index=6
        )

    x_col = numeric_features[x_label]
    y_col = numeric_features[y_label]

    subset = df[[x_col, y_col, "fuel"]].dropna()

    x_low, x_high = subset[x_col].quantile([0.01, 0.99])
    y_low, y_high = subset[y_col].quantile([0.01, 0.99])

    subset = subset[
        subset[x_col].between(x_low, x_high)
        & subset[y_col].between(y_low, y_high)
    ]

    chart = alt.Chart(subset).mark_circle(
        size=50,
        opacity=0.6
    ).encode(
        x=alt.X(
            x_col,
            title=x_label,
            scale=alt.Scale(zero=False)
        ),
        y=alt.Y(
            y_col,
            title=y_label,
            scale=alt.Scale(zero=False)
        ),
        color=alt.Color("fuel:N", title="Тип топлива"),
        tooltip=[x_col, y_col, "fuel"]
    ).interactive()

    st.altair_chart(chart, use_container_width=True)

    st.caption(
        "Значения за пределами 1-го и 99-го "
        "исключаются для корректного отображения."
    )

    st.divider()

    ctrl1, ctrl2 = st.columns(2)

    with ctrl2:
        cat_choice = st.selectbox(
            "Медиана по:",
            ["fuel", "seller_type", "transmission", "owner", "seats"],
        )

    with ctrl1:
        numeric_features = {
            "Цена": "selling_price",
            "Год выпуска": "year",
            "Пробег, км": "km_driven",
            "Пробег на единицу топлива": "mileage",
            "Объём двигателя": "engine",
            "Мощность двигателя": "max_power",
            "Количество мест": "seats"
        }

        selected_label = st.selectbox(
            "Распределение:",
            options=list(numeric_features.keys())
        )

    selected_col = numeric_features[selected_label]

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Распределение числовых признаков**")

        selected_col = numeric_features[selected_label]
        values = df[selected_col].dropna()

        # Для года показываем количество автомобилей каждого года
        if selected_col == "year":
            chart_data = values.value_counts().sort_index()
            chart_data.index = chart_data.index.astype(str)

        else:
            # Для цены используем логарифмические интервалы
            if selected_col == "selling_price":
                bins = np.expm1(
                    np.linspace(
                        np.log1p(values.min()),
                        np.log1p(values.max()),
                        36
                    )
                )
            else:
                bins = np.histogram_bin_edges(values, bins=35)

            counts, edges = np.histogram(values, bins=bins)

            labels = [
                f"{edges[i]:,.0f}–{edges[i + 1]:,.0f}"
                for i in range(len(edges) - 1)
            ]

            chart_data = pd.Series(
                counts,
                index=pd.CategoricalIndex(
                    labels,
                    categories=labels,
                    ordered=True
                )
            )

        st.bar_chart(chart_data)

    with col2:
        st.write(f"**Медианная цена по `{cat_choice}`**")
        st.bar_chart(df.groupby(cat_choice)["selling_price"].median())

    st.write("**Корреляции числовых признаков**")
    numeric_for_corr = ["selling_price", "year", "km_driven",
                        "mileage", "engine", "max_power", "seats"]
    corr = df[numeric_for_corr].corr(numeric_only=True).round(2)
    st.dataframe(
        corr.style.background_gradient(cmap="RdBu", vmin=-1, vmax=1)
                  .format("{:.2f}"),
        use_container_width=True,
    )

    st.write("**Описательные статистики**")
    st.dataframe(df[numerical].describe())

with tab_pred:
    uploaded = st.file_uploader("Загрузите CSV", type="csv")
    if uploaded:
        df_in = pd.read_csv(uploaded)
        try:
            df_in["predicted_price"] = np.round(model.predict(to_features(df_in)), 0)
            st.dataframe(df_in)
            st.download_button(
                "Скачать CSV", df_in.to_csv(index=False).encode("utf-8-sig"), "predictions.csv", "text/csv")
        except Exception as e:
            st.error(f"Ошибка: {e}")

    st.divider()
    st.write("Или заполните поля:")
    with st.form("car"):
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            year = st.number_input("Год", 1980, 2026, 2017)
        with c2:
            km = st.number_input("Пробег, км", 0, value=60000, step=1000)
        with c3:
            mileage = st.number_input("Расход, kmpl", 0.0, value=20.0)
        with c4:
            engine = st.number_input("Объём, CC", 0, value=1200)
        with c5:
            power = st.number_input("Мощность, bhp", 0.0, value=80.0)

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            seats = st.selectbox("Мест", [5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
        with c2:
            fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "LPG", "CNG"])
        with c3:
            seller = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
        with c4:
            trans = st.selectbox("КПП", ["Manual", "Automatic"])
        with c5:
            owner = st.selectbox(
                "Владелец",
                ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"]
            )

        ok = st.form_submit_button("Оценить")

    if ok:
        car = pd.DataFrame([{
            "year": year, "km_driven": km, "mileage": mileage, "engine": engine,
            "max_power": power, "seats": seats, "fuel": fuel,
            "seller_type": seller, "transmission": trans, "owner": owner,
        }])
        price = model.predict(to_features(car))[0]
        st.success(f"Оценочная стоимость: **{price:,.0f}**".replace(",", " "))

with tab_coef:
    coefs = pd.Series(model.coef_, index=feature_cols)

    coef_df = (
        coefs.rename("coefficient")
        .rename_axis("feature")
        .reset_index()
        .sort_values("coefficient")
    )

    max_abs = coefs.abs().max()

    st.write("**Веса признаков** (положительные — дороже, отрицательные — дешевле)")

    coef_min = coefs.min()
    coef_max = coefs.max()

    chart = alt.Chart(coef_df).mark_bar().encode(
        x=alt.X(
            "coefficient:Q",
            title="Коэффициент",
            scale=alt.Scale(
                domain=[coef_min, coef_max],
                zero=True
            )
        ),
        y=alt.Y(
            "feature:N",
            title="Признак",
            sort=alt.SortField(
                field="coefficient",
                order="ascending"
            )
        ),
        color=alt.Color(
            "coefficient:Q",
            scale=alt.Scale(
                domain=[coef_min, 0, coef_max],
                range=["#d95f5f", "#f2f2f2", "#2e9d62"]
            ),
            legend=None
        ),
        tooltip=[
            alt.Tooltip("feature:N", title="Признак"),
            alt.Tooltip("coefficient:Q", title="Коэффициент", format=".4f")
        ]
    ).properties(
        height=max(300, len(coef_df) * 25)
    )

    st.altair_chart(chart, use_container_width=True)