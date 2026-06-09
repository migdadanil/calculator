import warnings

warnings.filterwarnings("ignore")
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

import ssl

ssl._create_default_https_context = ssl._create_unverified_context
df = sns.load_dataset("titanic")

print(df.shape)
print(df.head())
print(df.dtypes)
print(df.isnull().sum())

df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
df = df.drop(columns=["deck", "embark_town", "alive", "who", "adult_male"])

df["pclass"] = df["pclass"].astype("category")
df["sex"] = df["sex"].astype("category")
df["embarked"] = df["embarked"].astype("category")
df["survived"] = df["survived"].astype(int)

print(df.dtypes)
print(df.isnull().sum())

sns.set_theme(style="whitegrid")

plt.figure(figsize=(10, 5))
sns.histplot(data=df, x="age", hue="survived", kde=True, bins=30, alpha=0.6)
plt.title("Распределение возраста пассажиров")
plt.xlabel("Возраст, лет")
plt.ylabel("Количество пассажиров")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
sns.scatterplot(
    data=df[df["fare"] < 300], x="age", y="fare", hue="survived", style="sex", alpha=0.7
)
plt.title("Зависимость стоимости билета от возраста")
plt.xlabel("Возраст, лет")
plt.ylabel("Стоимость билета ($)")
plt.legend(title="Выжил / Пол", bbox_to_anchor=(1.01, 1))
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
df_temp = df[df["fare"] < 200].copy()
df_temp["pclass"] = df_temp["pclass"].astype(str)
sns.violinplot(
    data=df_temp, x="pclass", y="fare", hue="survived", split=True, inner="quart"
)
plt.title("Распределение стоимости билета по классу и исходу")
plt.xlabel("Класс каюты")
plt.ylabel("Стоимость билета ($)")
plt.legend(title="Выжил")
plt.tight_layout()
plt.show()

corr = df[["age", "fare", "sibsp", "parch"]].corr()
plt.figure(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Матрица корреляций числовых признаков")
plt.tight_layout()
plt.show()

fig = px.scatter(
    df[df["fare"] < 300],
    x="age",
    y="fare",
    color="survived",
    symbol="sex",
    title="Зависимость стоимости билета от возраста (Plotly)",
    labels={
        "age": "Возраст, лет",
        "fare": "Стоимость ($)",
        "survived": "Выжил",
        "sex": "Пол",
    },
    opacity=0.7,
)
fig.show()

line_data = df.groupby(["pclass", "sex"], observed=True)["age"].mean().reset_index()
line_data.columns = ["Класс", "Пол", "Средний возраст"]
line_data["Класс"] = line_data["Класс"].astype(str)

fig = px.line(
    line_data,
    x="Класс",
    y="Средний возраст",
    color="Пол",
    markers=True,
    title="Средний возраст пассажиров по классу и полу",
    labels={"Класс": "Класс каюты", "Средний возраст": "Средний возраст, лет"},
)
fig.show()

bar_data = (
    df.groupby(["pclass", "survived"], observed=True).size().reset_index(name="count")
)
bar_data["pclass"] = bar_data["pclass"].astype(str)

fig = px.bar(
    bar_data,
    x="pclass",
    y="count",
    color="survived",
    barmode="group",
    title="Количество выживших и погибших по классу каюты",
    labels={
        "pclass": "Класс каюты",
        "count": "Количество пассажиров",
        "survived": "Выжил",
    },
    text="count",
)
fig.update_traces(textposition="outside")
fig.show()

pivot = df.pivot_table(
    values="fare", index="sex", columns="pclass", aggfunc="mean", observed=True
).round(1)

fig = px.imshow(
    pivot,
    text_auto=True,
    color_continuous_scale="Blues",
    title="Средняя стоимость билета по полу и классу",
    labels={"x": "Класс каюты", "y": "Пол", "color": "Стоимость ($)"},
)
fig.update_layout(xaxis_title="Класс каюты", yaxis_title="Пол")
fig.show()

age_by_class = df.groupby("pclass", observed=True)["age"].mean().round(1)
fare_by_class = df.groupby("pclass", observed=True)["fare"].mean().round(1)
count_by_class = df.groupby("pclass", observed=True).size()

classes = ["1", "2", "3"]

fig = go.Figure()

fig.add_trace(
    go.Bar(
        x=classes,
        y=age_by_class.values,
        name="Средний возраст",
        visible=True,
        text=age_by_class.values,
        textposition="outside",
    )
)
fig.add_trace(
    go.Bar(
        x=classes,
        y=fare_by_class.values,
        name="Средний тариф ($)",
        visible=False,
        text=fare_by_class.values,
        textposition="outside",
    )
)
fig.add_trace(
    go.Bar(
        x=classes,
        y=count_by_class.values,
        name="Кол-во пассажиров",
        visible=False,
        text=count_by_class.values,
        textposition="outside",
    )
)

fig.update_layout(
    title="Статистика по классам каюты",
    xaxis_title="Класс каюты",
    yaxis_title="Значение",
    updatemenus=[
        dict(
            type="dropdown",
            x=0.0,
            y=1.15,
            showactive=True,
            buttons=[
                dict(
                    label="Средний возраст",
                    method="update",
                    args=[
                        {"visible": [True, False, False]},
                        {"title": "Средний возраст по классу каюты"},
                    ],
                ),
                dict(
                    label="Средний тариф",
                    method="update",
                    args=[
                        {"visible": [False, True, False]},
                        {"title": "Средний тариф по классу каюты"},
                    ],
                ),
                dict(
                    label="Кол-во пассажиров",
                    method="update",
                    args=[
                        {"visible": [False, False, True]},
                        {"title": "Количество пассажиров по классу каюты"},
                    ],
                ),
            ],
        )
    ],
)
fig.show()

print("Сравнение Seaborn и Plotly")
print("-" * 40)
print("Seaborn:")
print("  Удобен для статистической визуализации")
print("  Тесная интеграция с pandas и matplotlib")
print("  Минимум кода для красивых графиков")
print("  Графики статичные, подходят для отчётов")
print("  Сложнее кастомизировать по сравнению с Plotly")
print()
print("Plotly:")
print("  Интерактивные графики — zoom, hover, dropdown")
print("  Удобен для веб-приложений и дашбордов")
print("  Больше типов графиков и возможностей")
print("  Более многословный синтаксис")
print("  Экспорт в HTML без потери интерактивности")
