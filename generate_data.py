

import numpy as np
import pandas as pd

np.random.seed(42)
n = 200

genders = np.random.choice(["Male", "Female"], n, p=[0.44, 0.56])
ages = np.random.randint(18, 70, n)

# Create income-spending clusters that mimic real-world patterns
income = np.zeros(n)
spending = np.zeros(n)

cluster_defs = [
    # (mean_income, std_income, mean_spending, std_spending, count)
    (30,  8,  80, 10, 40),   # Low income, High spending (young impulse buyers)
    (80, 10,  75, 10, 40),   # High income, High spending (premium customers)
    (55,  8,  50,  8, 40),   # Middle income, Average spending
    (30,  8,  20,  8, 40),   # Low income, Low spending (budget-conscious)
    (80, 10,  20,  8, 40),   # High income, Low spending (conservative wealthy)
]

idx = 0
for mean_i, std_i, mean_s, std_s, count in cluster_defs:
    income[idx:idx+count] = np.clip(np.random.normal(mean_i, std_i, count), 15, 137)
    spending[idx:idx+count] = np.clip(np.random.normal(mean_s, std_s, count), 1, 99)
    idx += count

df = pd.DataFrame({
    "CustomerID":    range(1, n + 1),
    "Gender":        genders,
    "Age":           ages,
    "Annual_Income": income.round(1),
    "Spending_Score": spending.round(1),
})

df.to_csv("mall_customers.csv", index=False)
print(f"Dataset saved: {len(df)} rows")
print(df.head())
