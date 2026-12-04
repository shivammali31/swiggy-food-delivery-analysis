# Swiggy Food Delivery Data Analysis

**Student:** Shivam | **Tools used:** Python (Pandas, NumPy, Matplotlib, Seaborn, SciPy), Jupyter Notebook

## 1. Project overview

Swiggy wants to understand how customers order, how well deliveries perform and what affects customer ratings. This project cleans a year of order data and runs exploratory analysis across cities, restaurants, food categories and time periods. The audience is Swiggy's management team, who need clear findings and practical actions to improve delivery speed, satisfaction and growth.

## 2. Dataset

- **Size:** 15,000 orders and 15 columns (Order_ID, Customer_ID, City, Restaurant_Name, Food_Category, Order_Date, Order_Time, Order_Value, Delivery_Time, Rating, Payment_Method, Order_Status, Distance_km, Discount, Delivery_Fee).
- **Date range:** 1 Jan 2025 to 31 Dec 2025. **Coverage:** 10 cities, 40 restaurants, 10 food categories, 12,981 unique customers.
- **What the brief asked for (4 objectives):**
  1. Overall order and customer patterns (spend, popular categories and restaurants, top cities, ratings, payments, status)
  2. Relationships between order value, delivery time, ratings, cities and food choices
  3. Performance comparison across cities, categories and restaurants
  4. Ordering trends (busiest days and hours, category popularity by time) and recommendations

## 3. Data preparation

- **Checks done:** missing values (none), duplicate rows and duplicate Order_IDs (none), text whitespace (none), data types, invalid values (no ratings outside 1 to 5, no zero or negative values for value, time, distance, discount or fee) and outliers (IQR rule).
- **Outliers:** about 2.6% of orders are high-value and about 2% are very slow deliveries. They look like real behaviour (large group orders, long distances), so I kept them.
- **Fields I created:** Order_DateTime, Month, Day_Name, Is_Weekend, Hour, Time_Period (Morning, Lunch, Evening, Dinner, Late night), Delivery_Band, Distance_Band, Value_Band, Is_Discounted, Is_Delivered.
- **How I treated cancelled and returned orders:** I kept them in the dataset and compared them with delivered orders. Cancelled and returned orders make up 6.1% of orders and Rs 5.5 lakh (6.0%) of gross order value, so I report that value separately instead of treating it as confirmed revenue.
- **Original data:** `data/Swiggy_Food_Delivery_Data_Analysis.csv` is untouched. The cleaned version with the new fields is `data/cleaned_data.csv`.

## 4. Metric definitions

- Average Order Value = `Order_Value.mean()` = total order value / number of orders
- Cancellation Rate % = cancelled orders / all orders x 100
- Return Rate % = returned orders / all orders x 100
- Peak hours = orders placed from 19:00 to 23:59 (the hours where average delivery time jumps from about 40 to about 46 minutes)
- Delivery bands = up to 30, 31 to 45, 46 to 60 and 61 to 90 minutes
- Category share by period = category orders / all orders in that time period x 100
- Statistical tests: Pearson correlation, one-way ANOVA (city and category differences), chi-square (status vs groups, orders by day) and Welch t-test (peak vs off-peak delivery time). A difference is called real only when p < 0.05.

## 5. Analysis preview

![Orders by hour](images/14_orders_and_delivery_time_by_hour.png)
![Delivery time vs rating](images/08_delivery_time_vs_rating.png)

All 18 charts are in the `images/` folder, and the full PDF report is `report/Swiggy_Analysis_Report.pdf`.

## 6. Key findings

1. **North Indian and Biryani lead.** North Indian is 16.0% of orders (2,402) and Biryani 13.2% (1,986), together 29.3%. Punjabi Tadka is the most ordered restaurant (634 orders), and the four North Indian restaurants take the top four spots.
2. **Customers typically spend about Rs 560 to Rs 610.** The average order is Rs 612 and the median Rs 558, with the middle 50% of orders between Rs 400 and Rs 767. Spend is right-skewed, so a small number of big orders pulls the average up. UPI is the main payment method (41.8%), followed by credit card (22.0%).
3. **Distance and peak hours drive delivery time, not order value.** Order value has no link with delivery time (r = 0.001). Distance does (r = 0.84): every extra km adds about 4.1 minutes, and deliveries over 10 km average 73 minutes against 29 minutes under 2.5 km.
4. **Slow delivery hurts ratings.** Average rating falls from 4.21 for deliveries up to 30 minutes to 3.65 for deliveries over 60 minutes (r = -0.39). Ratings below 3.0 are 7.4% of orders in the slowest band, against 0.5% in the fastest.
5. **Evenings are the pressure point.** 51.8% of orders come between 19:00 and 23:59, with 20:00 the busiest hour (1,886 orders). In those hours the average delivery time rises from 40.3 to 46.0 minutes, the share of deliveries over 60 minutes rises from 9.8% to 16.6%, and the average rating drops from 4.02 to 3.96. Distance is the same in both periods, so the cause is load, not longer trips.
6. **Cities, categories, days and months look alike.** Average order value differs by only Rs 20 across cities (ANOVA p = 0.81), category ratings differ by 0.02 points (p = 0.97), and daily order counts are statistically equal (p = 0.41). Tuesday is the busiest day (2,207 orders) and Friday the quietest (2,080), but that gap is within normal variation. Monthly orders are flat at about 41 per day.
7. **Cancellations and returns:** 4.65% of orders are cancelled and 1.47% returned. Wallet has the highest cancellation rate (5.79%) and Mumbai the highest return rate (2.05%), but these gaps are not statistically significant (p > 0.39), so I would not act on them yet.

## 7. Recommendations

1. **Add delivery capacity from 19:00 to 23:00.** This window has 51.8% of orders and a delivery time about 6 minutes longer than the rest of the day. Evening rider incentives, or shifting partners from quieter hours, would protect ratings, because every extra 15 minutes costs roughly 0.2 rating points.
2. **Shorten long-distance deliveries.** Delivery time grows 4.1 minutes per km, and orders over 7.5 km take 57 to 73 minutes. Swiggy can limit the delivery radius for slow restaurants, add dark kitchens or partner restaurants near far-away customer clusters, and show honest ETAs for long trips.
3. **Promote North Indian and Biryani restaurants, and grow Healthy and Continental.** The two leaders bring 29.3% of orders, while Healthy (6.3%) and Continental (5.9%) are the smallest categories. Their ratings match the leaders (3.98 to 3.99), so the gap looks like awareness, not quality. Targeted offers could grow them.
4. **Use Rs 400 to Rs 767 as the core price range.** Bundles and free-delivery thresholds placed just above the typical order (about Rs 600 to Rs 800) can lift basket size, because order value does not slow delivery down.
5. **Monitor cancellations by payment method and city before acting.** The differences found are too small to be proven, but a monthly dashboard would show whether the wallet cancellation rate (5.79%) or Mumbai's return rate (2.05%) is a real trend.

## 8. How to use this repository

- `notebooks/swiggy_eda.ipynb` has the full analysis with outputs and charts (open in Jupyter or GitHub).
- To re-run everything from the repo root: `pip install -r requirements.txt` then `python src/swiggy_analysis.py`. This rebuilds `data/cleaned_data.csv` and all charts in `images/`.

```
swiggy-food-delivery-analysis/
├── README.md
├── requirements.txt
├── data/
│   ├── Swiggy_Food_Delivery_Data_Analysis.csv   (original, unedited)
│   └── cleaned_data.csv                         (with derived fields)
├── notebooks/
│   └── swiggy_eda.ipynb
├── src/
│   └── swiggy_analysis.py
├── images/                                       (18 charts)
└── report/
    └── Swiggy_Analysis_Report.pdf
```

## 9. Limitations

- The data covers one year (2025) and only 15,000 orders, so seasonality across several years cannot be judged.
- Order_Value is used as given. The dataset does not say whether it is before or after discount and delivery fee.
- There is no customer demographic, rider, weather or traffic data, so causes behind delivery delays can only be inferred from distance and time of day.
- Each restaurant appears in every city with a small sample (15 to 80 orders), so restaurant-level comparisons inside a city should be read as indicative.
- Correlation does not prove causation. Slow delivery goes with lower ratings, but other factors may also play a part.
