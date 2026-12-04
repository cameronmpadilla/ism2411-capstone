"""
ISM2411 Capstone - Small-Business Loan Portfolio Analysis
Author: Cameron Padilla
Date:   12/03/2026

Business Questions:
  1. How does the default rate change as credit scores fall?
  2. Which industries make the bank money, and which lose it?
  3. Do riskier borrowers pay enough extra interest to cover the losses?

AI Disclosure: In this project, I used AI to understand error messages that showed up when I typed in the code incorrectly. I then took the information provided by the AI to correct my code so that the error message went away.

"""
from turtle import color

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ──────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"   # ← your dataset's file
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names
# Reason: I did this to make it easier to reference columns in code, and to avoid errors from typos or case sensitivity.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers, in this case it is the application date
# Reason: cannot attribute revenue without an application date
df = df.dropna(subset=['application_date'])

# Parse application_date — coerce bad dates to NaT
# Reason: some dates are in the wrong format, and so this code will convert them to NaT (Not a Time) so that they can be identified.
df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")
print(df['application_date'].isna().sum())
bad_dates = df[df['application_date'].isna()]
print(bad_dates)

# Fix loan_amount and profit: strip "$" and ",", convert to float
# Reason: the loan_amount and profit columns are currently strings, and this code will convert them into floats so they can be used for calculations.
df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)
print(df['loan_amount'].dtype)
print(df['profit'].dtype)

# Exclude returns (negative profit)
# Reason: question focuses on which loans pay off, not which ones lose money/are owed. 
df = df[df["profit"] >= 0]

# Remove impossible values that describe() reveals
# Reason: a quantity of 9999 is a placeholder someone typed, not a real order so I had to remove it from the maximum employees value.
print(df.describe())
df = df[df["employees"] != 9999]

# Fill missing credit_score with median (low %, aggregate impact minimal)
# Reason: the credit_score column has missing values, and it is also a float so I filled the missing values with the median so that it would not skew the data.
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Fix category typos: case and spaces first, then the misspellings that value_counts() shows. 
# Reason: I did this to fix the typo that was with Construction and Restaurants so that they data numbers could all go into the same category. 
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace({"Resturants": "Restaurants", "Constrction": "Construction"})
print(df['industry'].value_counts())

# Remove duplicates
# Reason: duplicates can skew the data and make it look like there are more loans than there actually are, so I removed them to get a more accurate representation of the data.
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["application_month"] = df["application_date"].dt.month
df["application_quarter"] = df["application_date"].dt.quarter
df["revenue"]= df["profit"] * df["loan_amount"]

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nProfit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# How does the current rate change as credit scores fall?
df["credit_group"] = pd.cut(df["credit_score"],bins=[300, 600, 700, 800, 850],labels=["Poor", "Fair", "Good", "Excellent"])
default_counts = (df[df["loan_status"] == "Current"].groupby("credit_group").size())

plt.bar(default_counts.index, default_counts.values, color='#fabf24')
plt.title("Current Rate by Credit Score")
plt.xlabel("Credit Score")
plt.ylabel("Current Rate")
plt.tight_layout()
plt.savefig("charts/Current_Rate_by_Credit_Score.png", dpi=150, bbox_inches="tight")
plt.show()
# A fair credit score had the highest current rate of 1700

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which industries make the bank money, and which lose it?

profit_by_industry = df.groupby("industry")["profit"].mean()
print(profit_by_industry)

plt.figure(figsize = (8, 5))
plt.bar(profit_by_industry.index, profit_by_industry.values, color='#fabf24')
plt.title("Average Profit by Industry")
plt.xlabel("Industry")
plt.ylabel("Average Profit ($)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("charts/Average_Profit_by_Industry.png", dpi=150, bbox_inches="tight")
plt.show()

# Restaurants drove the highest average profit of $6,000

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Do riskier borrowers pay enough extra interest to cover the losses?

df["credit_group"] = pd.cut(df["credit_score"],bins=[300, 600, 700, 800, 850],labels=["Poor", "Fair", "Good", "Excellent"])
risk_analysis = df.groupby('credit_group').agg({'interest_rate': 'mean', 'profit': 'mean'})
print(risk_analysis)

plt.figure(figsize = (8, 5))
plt.bar(risk_analysis.index, risk_analysis['interest_rate'], color = '#3b82f6')
plt.title('Interest Rate by Credit Score')
plt.xlabel('Credit Score')
plt.ylabel('Interest Rate')
plt.tight_layout()
plt.savefig("charts/Interest_Rate_by_Credit_Score.png", dpi=150, bbox_inches="tight")
plt.show()

# The highest interest rates come from borrowers with poor credit scores, at an interest rate of 14.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
