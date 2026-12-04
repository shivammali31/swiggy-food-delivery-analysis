"""Swiggy Food Delivery Data Analysis - runs the full cleaning + EDA pipeline.
Usage (from repo root): python src/swiggy_analysis.py
Saves charts to images/ and cleaned data to data/cleaned_data.csv"""

import matplotlib
matplotlib.use('Agg')


# # Swiggy Food Delivery Data Analysis
# **SapphireIQ project** | Tools: Python, Pandas, NumPy, Matplotlib, Seaborn
# 
# This notebook covers data exploration, cleaning and EDA for 15,000 Swiggy food orders (2025), organised by the four project objectives:
# 1. Overall order and customer patterns
# 2. Relationships between orders and delivery performance
# 3. Performance comparison across cities, categories and restaurants
# 4. Ordering trends and recommendations

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 12, "axes.titleweight": "bold"})

ROOT = ".." if os.path.basename(os.getcwd()) == "notebooks" else "."
IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(IMG, name), dpi=130, bbox_inches="tight")


# ## 1. Load and explore the data

df = pd.read_csv(os.path.join(ROOT, "data", "Swiggy_Food_Delivery_Data_Analysis.csv"))
print("Rows, columns:", df.shape)
print()
df.info()
df.head()

print(df.describe().round(2).T.to_string())
print()
print(df.describe(include="object").T[["count", "unique", "top", "freq"]].to_string())


# ## 2. Data cleaning and quality checks
# Checks: missing values, duplicates, data types, invalid values and outliers.

print("Missing values per column:")
print(df.isna().sum().to_string())
print("\nDuplicate rows:", df.duplicated().sum())
print("Duplicate Order_IDs:", df["Order_ID"].duplicated().sum())

# whitespace / inconsistent text check on categorical columns
for c in ["City", "Restaurant_Name", "Food_Category", "Payment_Method", "Order_Status"]:
    assert (df[c] == df[c].str.strip()).all(), c
print("No stray whitespace in text columns")

# logical validity checks
checks = {
    "Rating outside 1-5": (~df["Rating"].between(1, 5)).sum(),
    "Order_Value <= 0": (df["Order_Value"] <= 0).sum(),
    "Delivery_Time <= 0": (df["Delivery_Time"] <= 0).sum(),
    "Distance_km <= 0": (df["Distance_km"] <= 0).sum(),
    "Negative Discount": (df["Discount"] < 0).sum(),
    "Negative Delivery_Fee": (df["Delivery_Fee"] < 0).sum(),
}
print()
print(pd.Series(checks).to_string())

# Outlier check using the IQR rule (outliers are flagged, not removed)
rows = []
for c in ["Order_Value", "Delivery_Time", "Distance_km", "Delivery_Fee", "Discount"]:
    q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = ((df[c] < lo) | (df[c] > hi)).sum()
    rows.append([c, round(lo, 1), round(hi, 1), n, round(100 * n / len(df), 2)])
print(pd.DataFrame(rows, columns=["column", "lower_fence", "upper_fence", "outliers", "pct"]).to_string(index=False))


# **Decision:** the data has no missing values, duplicates or invalid values. The IQR rule flags some high-value orders (large group orders are realistic) and some long, long-distance deliveries, so I **keep all rows**. Removing them would hide real behaviour. Cancelled and returned orders are also kept and analysed as their own group.


# ## 3. Feature engineering

df["Order_DateTime"] = pd.to_datetime(df["Order_Date"] + " " + df["Order_Time"])
df["Order_Date"] = pd.to_datetime(df["Order_Date"])
df["Month"] = df["Order_DateTime"].dt.month
df["Month_Name"] = df["Order_DateTime"].dt.strftime("%b")
df["Day_Name"] = df["Order_DateTime"].dt.day_name()
df["Is_Weekend"] = df["Day_Name"].isin(["Saturday", "Sunday"])
df["Hour"] = df["Order_DateTime"].dt.hour

df["Time_Period"] = pd.cut(
    df["Hour"], bins=[9, 11, 15, 18, 22, 23],
    labels=["Morning (10-11)", "Lunch (12-15)", "Evening (16-18)", "Dinner (19-22)", "Late night (23)"])

df["Is_Discounted"] = df["Discount"] > 0
df["Is_Delivered"] = df["Order_Status"] == "Delivered"
df["Delivery_Band"] = pd.cut(df["Delivery_Time"], [0, 30, 45, 60, 90],
                             labels=["<=30 min", "31-45 min", "46-60 min", "61-90 min"])
df["Distance_Band"] = pd.cut(df["Distance_km"], [0, 2.5, 5, 7.5, 10, 20],
                             labels=["0-2.5 km", "2.5-5 km", "5-7.5 km", "7.5-10 km", "10+ km"])
df["Value_Band"] = pd.cut(df["Order_Value"], [0, 300, 600, 900, 1200, 3000],
                          labels=["<300", "300-600", "600-900", "900-1200", "1200+"])

df.to_csv(os.path.join(ROOT, "data", "cleaned_data.csv"), index=False)
print("Date range:", df["Order_Date"].min().date(), "to", df["Order_Date"].max().date())
print("Cleaned file saved with", df.shape[1], "columns")
df[["Order_ID", "Order_DateTime", "Day_Name", "Hour", "Time_Period", "Delivery_Band"]].head()


# ## 4. Objective 1: Overall order and customer patterns

ov = df["Order_Value"]
print(f"Total orders           : {len(df):,}")
print(f"Unique customers       : {df['Customer_ID'].nunique():,}")
print(f"Total order value      : Rs {ov.sum():,.0f}")
print(f"Average order value    : Rs {ov.mean():,.2f}")
print(f"Median order value     : Rs {ov.median():,.2f}")
print(f"Middle 50% of orders   : Rs {ov.quantile(.25):,.0f} to Rs {ov.quantile(.75):,.0f}")
print(f"Skewness               : {ov.skew():.2f} (right-skewed)")
rep = df["Customer_ID"].value_counts()
print(f"Customers with 1 order : {(rep == 1).mean():.1%}")
print(f"Customers with 2+ orders: {(rep >= 2).mean():.1%}")
print(f"Average rating         : {df['Rating'].mean():.2f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(ov, bins=40, kde=True, ax=ax[0], color="#4c3fb1")
ax[0].axvline(ov.mean(), color="red", ls="--", label=f"Mean Rs {ov.mean():.0f}")
ax[0].axvline(ov.median(), color="green", ls="--", label=f"Median Rs {ov.median():.0f}")
ax[0].set_title("Distribution of order value"); ax[0].set_xlabel("Order value (Rs)"); ax[0].legend()
sns.boxplot(x=ov, ax=ax[1], color="#9b8cf0")
ax[1].set_title("Order value spread and outliers"); ax[1].set_xlabel("Order value (Rs)")
save("01_order_value_distribution.png")
plt.close('all')

cat = df["Food_Category"].value_counts()
city = df["City"].value_counts()
print("Food categories (orders, share %):")
print(pd.DataFrame({"orders": cat, "share_%": (cat / len(df) * 100).round(1)}).to_string())
print("\nCities (orders, share %):")
print(pd.DataFrame({"orders": city, "share_%": (city / len(df) * 100).round(1)}).to_string())

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sns.barplot(x=cat.values, y=cat.index, ax=ax[0], palette="viridis")
ax[0].set_title("Orders by food category"); ax[0].set_xlabel("Orders")
for i, v in enumerate(cat.values): ax[0].text(v + 15, i, f"{v:,}", va="center", fontsize=9)
sns.barplot(x=city.values, y=city.index, ax=ax[1], palette="mako")
ax[1].set_title("Orders by city"); ax[1].set_xlabel("Orders")
for i, v in enumerate(city.values): ax[1].text(v + 5, i, f"{v:,}", va="center", fontsize=9)
ax[1].set_xlim(1300, 1650)
save("02_orders_by_category_and_city.png")
plt.close('all')

rest = df.groupby("Restaurant_Name").agg(Orders=("Order_ID", "count"),
        Category=("Food_Category", "first"), Avg_Rating=("Rating", "mean")).sort_values("Orders", ascending=False)
print("Top 10 restaurants by orders:")
print(rest.head(10).round(2).to_string())
print("\nBottom 5 restaurants by orders:")
print(rest.tail(5).round(2).to_string())

top = rest.head(10).iloc[::-1]
plt.figure(figsize=(9, 5))
plt.barh(top.index, top["Orders"], color=sns.color_palette("viridis", 10))
for i, (n, c) in enumerate(zip(top["Orders"], top["Category"])):
    plt.text(n + 5, i, f"{n}  ({c})", va="center", fontsize=9)
plt.xlim(0, 780); plt.title("Top 10 restaurants by number of orders"); plt.xlabel("Orders")
save("03_top_restaurants.png")
plt.close('all')

pay = df["Payment_Method"].value_counts()
status = df["Order_Status"].value_counts()
print("Payment methods (%):"); print((pay / len(df) * 100).round(1).to_string())
print("\nOrder status (%):"); print((status / len(df) * 100).round(2).to_string())
print("\nRating distribution (rounded, %):")
print(df["Rating"].round().value_counts(normalize=True).sort_index().mul(100).round(1).to_string())
print(f"Share of orders rated 4.0 or above: {(df['Rating'] >= 4).mean():.1%}")
print(f"Share of orders rated below 3.0   : {(df['Rating'] < 3).mean():.1%}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
sns.histplot(df["Rating"], bins=33, ax=ax[0], color="#2a9d8f")
ax[0].axvline(df["Rating"].mean(), color="red", ls="--"); ax[0].set_title("Customer rating distribution")
ax[1].pie(pay.values, labels=pay.index, autopct="%1.1f%%", startangle=90, colors=sns.color_palette("viridis", 5))
ax[1].set_title("Payment method share")
ax[2].pie(status.values, labels=status.index, autopct="%1.1f%%", startangle=90,
          colors=["#2a9d8f", "#e76f51", "#f4a261"], explode=[0, .05, .08])
ax[2].set_title("Order status")
save("04_ratings_payment_status.png")
plt.close('all')


# ## 5. Objective 2: Relationships between orders and delivery performance

num = ["Order_Value", "Delivery_Time", "Rating", "Distance_km", "Delivery_Fee", "Discount"]
corr = df[num].corr()
print(corr.round(3).to_string())
plt.figure(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1)
plt.title("Correlation matrix")
save("05_correlation_heatmap.png")
plt.close('all')

# Q1: Do higher-value orders take longer to deliver?
r, p = stats.pearsonr(df["Order_Value"], df["Delivery_Time"])
print(f"Order value vs delivery time: r = {r:.3f}, p = {p:.3f}")
print(df.groupby("Value_Band")["Delivery_Time"].agg(["count", "mean"]).round(1).to_string())

# What does drive delivery time? Distance.
r2, _ = stats.pearsonr(df["Distance_km"], df["Delivery_Time"])
print(f"\nDistance vs delivery time: r = {r2:.3f}")
print(df.groupby("Distance_Band")["Delivery_Time"].mean().round(1).to_string())

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
s = df.sample(3000, random_state=1)
ax[0].scatter(s["Order_Value"], s["Delivery_Time"], s=8, alpha=.4, color="#4c3fb1")
ax[0].set_title(f"Order value vs delivery time (r = {r:.2f})")
ax[0].set_xlabel("Order value (Rs)"); ax[0].set_ylabel("Delivery time (min)")
ax[1].scatter(s["Distance_km"], s["Delivery_Time"], s=8, alpha=.4, color="#e76f51")
m, b = np.polyfit(df["Distance_km"], df["Delivery_Time"], 1)
xs = np.linspace(0.5, 20, 50); ax[1].plot(xs, m * xs + b, color="black")
ax[1].set_title(f"Distance vs delivery time (r = {r2:.2f})")
ax[1].set_xlabel("Distance (km)"); ax[1].set_ylabel("Delivery time (min)")
save("06_value_distance_vs_delivery_time.png")
plt.close('all')
print(f"\nEach extra km adds about {m:.1f} minutes of delivery time.")

# Q2: Which cities have higher average order amounts?
city_aov = df.groupby("City")["Order_Value"].agg(["mean", "median", "count"]).sort_values("mean", ascending=False)
print(city_aov.round(1).to_string())
groups = [g["Order_Value"].values for _, g in df.groupby("City")]
F, p = stats.f_oneway(*groups)
print(f"\nANOVA across cities: F = {F:.2f}, p = {p:.3f}")
gap = city_aov["mean"].max() - city_aov["mean"].min()
print(f"Gap between highest and lowest city average: Rs {gap:.0f} ({gap / df['Order_Value'].mean():.1%} of overall mean)")

plt.figure(figsize=(9, 4.5))
ax = sns.barplot(x=city_aov.index, y=city_aov["mean"], palette="viridis")
ax.axhline(df["Order_Value"].mean(), color="red", ls="--", label="Overall average")
for i, v in enumerate(city_aov["mean"]): ax.text(i, v + 2, f"{v:.0f}", ha="center", fontsize=9)
ax.set_ylim(550, 640); ax.set_ylabel("Average order value (Rs)"); ax.set_title("Average order value by city")
plt.xticks(rotation=30); ax.legend()
save("07_avg_order_value_by_city.png")
plt.close('all')

# Q3: Is delivery time related to customer satisfaction?
r3, p3 = stats.pearsonr(df["Delivery_Time"], df["Rating"])
rho, _ = stats.spearmanr(df["Delivery_Time"], df["Rating"])
print(f"Delivery time vs rating: Pearson r = {r3:.3f}, Spearman rho = {rho:.3f}, p = {p3:.2g}")
band = df.groupby("Delivery_Band").agg(Orders=("Rating", "size"), Avg_Rating=("Rating", "mean"),
                                       Pct_below_3=("Rating", lambda x: (x < 3).mean() * 100))
print(band.round(2).to_string())

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
sns.barplot(x=band.index, y=band["Avg_Rating"], ax=ax[0], palette="RdYlGn_r")
for i, v in enumerate(band["Avg_Rating"]): ax[0].text(i, v + .02, f"{v:.2f}", ha="center")
ax[0].set_ylim(3, 4.4); ax[0].set_title("Average rating by delivery time"); ax[0].set_ylabel("Average rating")
sns.boxplot(data=df, x="Delivery_Band", y="Rating", ax=ax[1], palette="RdYlGn_r")
ax[1].set_title("Rating spread by delivery time")
save("08_delivery_time_vs_rating.png")
plt.close('all')

# Q4: Which food categories get higher ratings?
cr = df.groupby("Food_Category")["Rating"].agg(["mean", "count"]).sort_values("mean", ascending=False)
print(cr.round(3).to_string())
F, p = stats.f_oneway(*[g["Rating"].values for _, g in df.groupby("Food_Category")])
print(f"\nANOVA across categories: F = {F:.2f}, p = {p:.3f}")
print(f"Spread between best and worst category: {cr['mean'].max() - cr['mean'].min():.3f} rating points")

plt.figure(figsize=(9, 4.5))
ax = sns.barplot(x=cr["mean"], y=cr.index, palette="viridis")
for i, v in enumerate(cr["mean"]): ax.text(v + .003, i, f"{v:.2f}", va="center", fontsize=9)
ax.set_xlim(3.9, 4.05); ax.set_xlabel("Average rating"); ax.set_title("Average rating by food category")
save("09_rating_by_category.png")
plt.close('all')


# ## 6. Objective 3: Business performance across cities, categories and restaurants

pv = df.pivot_table(index="Food_Category", columns="City", values="Order_Value", aggfunc="mean")
plt.figure(figsize=(12, 6))
sns.heatmap(pv, annot=True, fmt=".0f", cmap="YlGnBu", cbar_kws={"label": "Avg order value (Rs)"})
plt.title("Average order value: food category x city"); plt.ylabel(""); plt.xlabel("")
save("10_heatmap_category_city_order_value.png")
plt.close('all')
best = pv.stack().sort_values(ascending=False)
print("Top 5 category-city combinations by average order value:")
print(best.head(5).round(0).to_string())
print("\nBottom 5:"); print(best.tail(5).round(0).to_string())

# Delivery time and rating by city
cdr = df.groupby("City").agg(Avg_Delivery_Time=("Delivery_Time", "mean"), Avg_Distance=("Distance_km", "mean"),
        Avg_Rating=("Rating", "mean"), Pct_over_60min=("Delivery_Time", lambda x: (x > 60).mean() * 100),
        Cancel_Rate=("Order_Status", lambda x: (x == "Cancelled").mean() * 100)).sort_values("Avg_Delivery_Time", ascending=False)
print(cdr.round(2).to_string())

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
sns.barplot(x=cdr.index, y=cdr["Avg_Delivery_Time"], ax=ax[0], palette="rocket_r")
ax[0].axhline(df["Delivery_Time"].mean(), color="black", ls="--", label="Overall average")
ax[0].set_ylim(40, 45); ax[0].set_title("Average delivery time by city (min)"); ax[0].tick_params(axis="x", rotation=40); ax[0].legend()
for i, v in enumerate(cdr["Avg_Delivery_Time"]): ax[0].text(i, v + .05, f"{v:.1f}", ha="center", fontsize=9)
cr2 = cdr.sort_values("Avg_Rating", ascending=False)
sns.barplot(x=cr2.index, y=cr2["Avg_Rating"], ax=ax[1], palette="viridis")
ax[1].set_ylim(3.9, 4.05); ax[1].set_title("Average rating by city"); ax[1].tick_params(axis="x", rotation=40)
for i, v in enumerate(cr2["Avg_Rating"]): ax[1].text(i, v + .002, f"{v:.2f}", ha="center", fontsize=9)
save("11_city_delivery_time_and_rating.png")
plt.close('all')

rp = df.pivot_table(index="Food_Category", columns="City", values="Rating", aggfunc="mean")
plt.figure(figsize=(12, 6))
sns.heatmap(rp, annot=True, fmt=".2f", cmap="RdYlGn", center=df["Rating"].mean())
plt.title("Average rating: food category x city"); plt.ylabel(""); plt.xlabel("")
save("12_heatmap_category_city_rating.png")
plt.close('all')

# Best restaurants per city (by order volume) and highest rated (minimum 30 orders for a fair comparison)
cr_city = df.groupby(["City", "Restaurant_Name"]).agg(Orders=("Order_ID", "count"),
          Category=("Food_Category", "first"), Avg_Rating=("Rating", "mean")).reset_index()
top_vol = cr_city.loc[cr_city.groupby("City")["Orders"].idxmax()].set_index("City")
elig = cr_city[cr_city["Orders"] >= 30]
top_rat = elig.loc[elig.groupby("City")["Avg_Rating"].idxmax()].set_index("City")
print("Most ordered restaurant in each city:")
print(top_vol[["Restaurant_Name", "Category", "Orders"]].to_string())
print("\nHighest rated restaurant in each city (30+ orders):")
print(top_rat[["Restaurant_Name", "Category", "Orders", "Avg_Rating"]].round(2).to_string())
print("\nOrders per restaurant per city: min", cr_city["Orders"].min(), "| median", int(cr_city["Orders"].median()), "| max", cr_city["Orders"].max())


# ## 7. Objective 4: Ordering trends

order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow = df.groupby("Day_Name").agg(Orders=("Order_ID", "count"), Revenue=("Order_Value", "sum"),
        Avg_Value=("Order_Value", "mean")).reindex(order)
print(dow.round(1).to_string())
print(f"\nBusiest day: {dow['Orders'].idxmax()} ({dow['Orders'].max():,}), quietest: {dow['Orders'].idxmin()} ({dow['Orders'].min():,})")
print(f"Average orders per weekday: {df[~df['Is_Weekend']].shape[0] / 5:.0f} | per weekend day: {df[df['Is_Weekend']].shape[0] / 2:.0f}")
chi, p_day = stats.chisquare(dow["Orders"])
print(f"Chi-square test for equal orders across days: chi2 = {chi:.2f}, p = {p_day:.2f} (not significant if p > 0.05)")
print(f"Weekday vs weekend average order value: Rs {df[~df['Is_Weekend']]['Order_Value'].mean():.0f} vs Rs {df[df['Is_Weekend']]['Order_Value'].mean():.0f}")

plt.figure(figsize=(9, 4.3))
colors = ["#e76f51" if d == dow["Orders"].idxmax() else "#6c63c7" for d in dow.index]
ax = sns.barplot(x=dow.index, y=dow["Orders"], palette=colors)
for i, v in enumerate(dow["Orders"]): ax.text(i, v + 8, f"{v:,}", ha="center", fontsize=9)
ax.set_ylim(1800, 2300); ax.set_title("Orders by day of week"); ax.set_ylabel("Orders")
save("13_orders_by_day.png")
plt.close('all')

hr = df.groupby("Hour").agg(Orders=("Order_ID", "count"), Avg_Delivery_Time=("Delivery_Time", "mean"),
        Avg_Rating=("Rating", "mean"), Cancel_Rate=("Order_Status", lambda x: (x == "Cancelled").mean() * 100))
print(hr.round(2).to_string())
peak_hours = hr["Orders"].nlargest(3).index.tolist()
print("\nTop 3 busiest hours:", sorted(peak_hours))
print(f"Share of orders between 19:00 and 22:59: {df['Hour'].between(19, 22).mean():.1%}")

fig, ax = plt.subplots(figsize=(11, 4.5))
bars = ax.bar(hr.index, hr["Orders"], color=["#e76f51" if h in peak_hours else "#6c63c7" for h in hr.index])
ax.set_xlabel("Hour of day"); ax.set_ylabel("Orders"); ax.set_xticks(hr.index)
ax2 = ax.twinx(); ax2.plot(hr.index, hr["Avg_Delivery_Time"], color="black", marker="o", label="Avg delivery time (min)")
ax2.set_ylabel("Avg delivery time (min)"); ax2.set_ylim(30, 50); ax2.grid(False); ax2.legend(loc="upper left")
ax.set_title("Orders and delivery time by hour of day")
save("14_orders_and_delivery_time_by_hour.png")
plt.close('all')

heat = df.pivot_table(index="Day_Name", columns="Hour", values="Order_ID", aggfunc="count").reindex(order)
plt.figure(figsize=(12, 4.5))
sns.heatmap(heat, annot=True, fmt="d", cmap="YlOrRd", cbar_kws={"label": "Orders"})
plt.title("Order volume: day of week x hour"); plt.xlabel("Hour"); plt.ylabel("")
save("15_heatmap_day_hour.png")
plt.close('all')

# Peak vs off-peak service quality
df["Peak"] = np.where(df["Hour"].between(19, 23), "Peak (19:00-23:59)", "Off-peak (10:00-18:59)")
pk = df.groupby("Peak").agg(Orders=("Order_ID", "count"), Avg_Delivery_Time=("Delivery_Time", "mean"),
        Avg_Rating=("Rating", "mean"), Avg_Distance=("Distance_km", "mean"),
        Pct_over_60min=("Delivery_Time", lambda x: (x > 60).mean() * 100),
        Cancel_Rate=("Order_Status", lambda x: (x == "Cancelled").mean() * 100))
print(pk.round(2).to_string())
t, p = stats.ttest_ind(df.loc[df["Peak"].str.startswith("Peak"), "Delivery_Time"],
                       df.loc[df["Peak"].str.startswith("Off"), "Delivery_Time"], equal_var=False)
print(f"\nWelch t-test on delivery time (peak vs off-peak): t = {t:.1f}, p = {p:.2g}")
print("Distance is about the same in both groups, so the extra time comes from peak-hour load, not longer trips.")

# Food category popularity by time period (share of orders within each period)
share = pd.crosstab(df["Food_Category"], df["Time_Period"], normalize="columns") * 100
print(share.round(1).to_string())
print("\nTop 3 categories in each period:")
for c in share.columns:
    print(f"  {c}: " + ", ".join(f"{k} ({v:.1f}%)" for k, v in share[c].nlargest(3).items()))
print("\nBiggest shifts vs overall mix (percentage points):")
overall = df["Food_Category"].value_counts(normalize=True) * 100
diff = share.sub(overall, axis=0).stack().sort_values()
print("  Falls: ", ", ".join(f"{a} @ {b} ({v:+.1f})" for (a, b), v in diff.head(2).items()))
print("  Rises: ", ", ".join(f"{a} @ {b} ({v:+.1f})" for (a, b), v in diff.tail(2).items()))

plt.figure(figsize=(11, 5.5))
sns.heatmap(share, annot=True, fmt=".1f", cmap="PuBuGn", cbar_kws={"label": "% of orders in period"})
plt.title("Food category share of orders by time period"); plt.ylabel(""); plt.xlabel("")
save("16_category_share_by_time_period.png")
plt.close('all')

mon = df.groupby("Month").agg(Orders=("Order_ID", "count"), Revenue=("Order_Value", "sum"), Avg_Value=("Order_Value", "mean"))
mon.index = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
print(mon.round(0).to_string())
print(f"\nPeak month: {mon['Orders'].idxmax()} ({mon['Orders'].max():,}) | lowest: {mon['Orders'].idxmin()} ({mon['Orders'].min():,})")
print("Orders per day: Feb = %.1f, rest of year = %.1f" % (mon.loc['Feb', 'Orders'] / 28, (len(df) - mon.loc['Feb', 'Orders']) / 337))

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(mon.index, mon["Orders"], marker="o", color="#4c3fb1")
ax.set_ylim(1000, 1400); ax.set_ylabel("Orders"); ax.set_title("Monthly order trend, 2025")
for i, v in enumerate(mon["Orders"]): ax.text(i, v + 15, f"{v:,}", ha="center", fontsize=8)
save("17_monthly_trend.png")
plt.close('all')


# ## 8. Order status: cancellations and returns

stt = df.groupby("Order_Status").agg(Orders=("Order_ID", "count"), Value=("Order_Value", "sum"), Avg_Value=("Order_Value", "mean"),
        Avg_Delivery_Time=("Delivery_Time", "mean"), Avg_Rating=("Rating", "mean"))
print(stt.round(1).to_string())
lost = df.loc[df["Order_Status"] != "Delivered", "Order_Value"].sum()
print(f"\nValue of cancelled + returned orders: Rs {lost:,.0f} = {lost / df['Order_Value'].sum():.1%} of gross order value")
print(f"Cancellation rate: {(df['Order_Status'] == 'Cancelled').mean():.2%} | Return rate: {(df['Order_Status'] == 'Returned').mean():.2%}")

rates = {}
for col in ["Payment_Method", "City", "Food_Category", "Delivery_Band"]:
    rates[col] = pd.crosstab(df[col], df["Order_Status"], normalize="index")[["Cancelled", "Returned"]] * 100
    print(f"\n% cancelled / returned by {col}:"); print(rates[col].round(2).to_string())

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
rates["Payment_Method"].sort_values("Cancelled").plot.bar(stacked=True, ax=ax[0], color=["#e76f51", "#f4a261"], rot=0)
ax[0].set_title("Cancelled and returned % by payment method"); ax[0].set_ylabel("% of orders"); ax[0].set_xlabel("")
rates["City"].sort_values("Cancelled").plot.bar(stacked=True, ax=ax[1], color=["#e76f51", "#f4a261"])
ax[1].set_title("Cancelled and returned % by city"); ax[1].set_xlabel("")
print("\nChi-square tests (is status linked to the group?):")
for col in ["Payment_Method", "City", "Food_Category", "Delivery_Band"]:
    chi, p, _, _ = stats.chi2_contingency(pd.crosstab(df[col], df["Order_Status"]))
    print(f"  {col:15s} chi2 = {chi:6.2f}, p = {p:.3f}")
save("18_status_rates.png")
plt.close('all')

print("Discount usage:", f"{df['Is_Discounted'].mean():.1%} of orders")
print(df.groupby("Is_Discounted").agg(Orders=("Order_ID", "count"), Avg_Value=("Order_Value", "mean"),
      Avg_Rating=("Rating", "mean"), Cancel_Rate=("Order_Status", lambda x: (x == "Cancelled").mean() * 100)).round(2).to_string())
print()
print(df.groupby("Payment_Method").agg(Orders=("Order_ID", "count"), Avg_Value=("Order_Value", "mean"),
      Avg_Rating=("Rating", "mean")).sort_values("Orders", ascending=False).round(2).to_string())


# ## 9. Summary of insights

fast = df[df["Delivery_Time"] <= 30]["Rating"].mean(); slow = df[df["Delivery_Time"] > 60]["Rating"].mean()
print("KEY NUMBERS")
print(f"- {len(df):,} orders, Rs {df['Order_Value'].sum() / 1e6:.2f} million gross value, average order Rs {df['Order_Value'].mean():.0f}")
print(f"- North Indian + Biryani = {(df['Food_Category'].isin(['North Indian', 'Biryani'])).mean():.1%} of orders")
print(f"- Order value has no link with delivery time (r = {df['Order_Value'].corr(df['Delivery_Time']):.3f})")
print(f"- Distance drives delivery time (r = {df['Distance_km'].corr(df['Delivery_Time']):.2f}); slower delivery goes with lower rating (r = {df['Delivery_Time'].corr(df['Rating']):.2f})")
print(f"- Rating: {fast:.2f} for deliveries <=30 min vs {slow:.2f} for >60 min")
print(f"- 19:00-23:59 holds {df['Hour'].between(19, 23).mean():.1%} of orders and is ~6 min slower than the rest of the day")
print(f"- Cancelled + returned = {(df['Order_Status'] != 'Delivered').mean():.1%} of orders")
