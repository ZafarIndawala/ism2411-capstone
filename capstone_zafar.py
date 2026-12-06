#ISM2411 Capstone — Accounts Payable Ledger Analysis
#Author: Zafar Indawala

# Business Questions
#
# 1. Which vendors receive the most money from the company?
# 2. Which departments spend the most money?
# 3. Which expense categories account for the largest share of spending?
# 4. Which payment terms have the highest late-payment rate?
# 5. Does company spending change throughout the year?
#
# AI Disclosure:
# I used Copilot to help create the tables, organize the project structure,
# and troubleshoot parts of the code.


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("--- Phase 1: Load Dataset ---")

# Load the dataset
df = pd.read_csv("data/capstone_accounting.csv")

# Basic inspection
print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Info:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDescriptive Statistics:")
print(df.describe())

# ==================================================
# OBSERVATIONS / CLEANING PLAN
#
# 1. Invoice Date contains 29 missing values and is
#    currently stored as text instead of datetime.
#
# 2. Department contains 103 missing values that
#    will need to be filled or flagged.
#
# 3. Days To Pay contains 96 missing values that
#    will need to be cleaned before analysis.
#
# 4. Amount is stored as text (object/string) and
#    will need to be converted to a numeric type.
#
# 5. The maximum value for Days To Pay is 9999,
#    which appears to be an impossible placeholder
#    value rather than a legitimate payment time.
#
# ==================================================

print("\n--- Phase 2: Cleaning Data ---")

# Standardize column names
# Reason: consistent lowercase column names are easier to work with
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove rows missing invoice_date
# Reason: invoice dates are required for trend and time analysis
df = df.dropna(subset=["invoice_date"])

# Convert invoice_date to datetime
# Reason: allows month and quarter calculations later
df["invoice_date"] = pd.to_datetime(
    df["invoice_date"],
    errors="coerce"
)

# Remove rows that became invalid dates
# Reason: bad dates cannot be used in analysis
df = df.dropna(subset=["invoice_date"])

# Fill missing department values
# Reason: keeps records while clearly identifying missing departments
df["department"] = df["department"].fillna("Unknown")

# Fill missing days_to_pay values with median
# Reason: median minimizes distortion from extreme values
df["days_to_pay"] = df["days_to_pay"].fillna(
    df["days_to_pay"].median()
)

# Clean amount column
# Remove dollar signs and commas
df["amount"] = (
    df["amount"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)

# Convert amount to float
df["amount"] = df["amount"].astype(float)

# Standardize expense category formatting
df["expense_category"] = (
    df["expense_category"]
    .str.strip()
    .str.title()
)

# Review categories before fixing misspellings
print("\nExpense Categories Before Cleaning:")
print(df["expense_category"].value_counts())

# Fix misspellings found in value_counts()
df["expense_category"] = df["expense_category"].replace({
    "Office Suplies": "Office Supplies",
    "Sofware": "Software"
})

# Verify categories after cleaning
print("\nExpense Categories After Cleaning:")
print(df["expense_category"].value_counts())

# Remove impossible placeholder value
# Reason: 9999 days is not a realistic payment time
df = df[df["days_to_pay"] != 9999]

# Remove duplicate rows
# Reason: duplicate invoices would double-count spending
df = df.drop_duplicates()

print("\nClean Shape:")
print(df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nClean Data Types:")
print(df.dtypes)

print("\n--- Phase 3: Derived Columns ---")

# Create month column
# Reason: helps analyze spending trends throughout the year
df["month"] = df["invoice_date"].dt.month_name()

# Create quarter column
# Reason: useful for quarterly spending analysis
df["quarter"] = df["invoice_date"].dt.quarter

# Create late_payment column
# Reason: allows us to measure late payment rates by terms,
# vendor, department, and category

df["late_payment"] = (
    ((df["payment_terms"] == "Net 15") & (df["days_to_pay"] > 15))
    | ((df["payment_terms"] == "Net 30") & (df["days_to_pay"] > 30))
    | ((df["payment_terms"] == "Net 60") & (df["days_to_pay"] > 60))
)

# Display sample of derived columns
print("\nDerived Columns Preview:")
print(
    df[
        [
            "invoice_date",
            "month",
            "quarter",
            "payment_terms",
            "days_to_pay",
            "late_payment"
        ]
    ].head()
)

# Count late payments
print("\nLate Payment Counts:")
print(df["late_payment"].value_counts())

print("\n--- Phase 4: Descriptive Summary ---")

# Summary statistics
print("\nDescriptive Statistics (Clean Data):")
print(df.describe())

# Total spending by department
print("\nSpending by Department:")
print(
    df.groupby("department")["amount"]
      .sum()
      .sort_values(ascending=False)
)

# Total spending by expense category
print("\nSpending by Category:")
print(
    df.groupby("expense_category")["amount"]
      .sum()
      .sort_values(ascending=False)
)

# Total spending by vendor
print("\nTop 10 Vendors:")
print(
    df.groupby("vendor")["amount"]
      .sum()
      .sort_values(ascending=False)
      .head(10)
)

# Late payment rate
print("\nLate Payment Rate:")
print(df["late_payment"].value_counts(normalize=True) * 100)

print("\n--- Phase 5: Business Question 1 ---")

# Business Question:
# Which vendors receive the most money from the company?

top_vendors = (
    df.groupby("vendor")["amount"]
      .sum()
      .sort_values(ascending=False)
      .head(10)
)

print("\nTop 10 Vendors by Spending:")
print(top_vendors)

plt.figure(figsize=(10, 6))

top_vendors.plot(kind="bar")

plt.title("Top 10 Vendors by Total Spending")
plt.xlabel("Vendor")
plt.ylabel("Total Spending ($)")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("charts/top_vendors.png")

plt.show()

# Finding:
# Ledgerly Cloud received the highest total spending at
# $3,281,080.78, followed by Northgate Consulting at
# $2,846,119.44 and Cobalt Software Co at $2,648,144.57.

print("\n--- Phase 6: Business Question 2 ---")

# Business Question:
# Which departments spend the most money?

department_spending = (
    df.groupby("department")["amount"]
      .sum()
      .sort_values(ascending=False)
)

print("\nDepartment Spending:")
print(department_spending)

plt.figure(figsize=(10, 6))

department_spending.plot(kind="bar")

plt.title("Total Spending by Department")
plt.xlabel("Department")
plt.ylabel("Total Spending ($)")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("charts/department_spending.png")

plt.show()

# Finding:
# Information Technology had the highest spending at
# $4,816,718.72. Marketing was second at $3,800,676.44,
# followed by Finance at $3,152,319.92.

print("\n--- Phase 7: Business Question 3 ---")

# Business Question:
# Which expense categories account for the largest share of spending?

category_spending = (
    df.groupby("expense_category")["amount"]
      .sum()
      .sort_values(ascending=False)
)

print("\nExpense Category Spending:")
print(category_spending)

plt.figure(figsize=(10, 6))

category_spending.plot(kind="bar")

plt.title("Total Spending by Expense Category")
plt.xlabel("Expense Category")
plt.ylabel("Total Spending ($)")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("charts/category_spending.png")

plt.show()

# Finding:
# Software was the largest expense category at
# $5,929,225.35, followed by Consulting at
# $5,214,608.78 and Equipment at $3,284,629.42.

print("\n--- Phase 8: Business Question 4 ---")

# Business Question:
# Which payment terms have the highest late-payment rate?

late_rate = (
    df.groupby("payment_terms")["late_payment"]
      .mean()
      .mul(100)
      .sort_values(ascending=False)
)

print("\nLate Payment Rate by Payment Terms (%):")
print(late_rate)

plt.figure(figsize=(8, 5))

late_rate.plot(kind="bar", color="orange")

plt.title("Late Payment Rate by Payment Terms")
plt.xlabel("Payment Terms")
plt.ylabel("Late Payment Rate (%)")
plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig("charts/late_payment_rate.png")

plt.show()

# Finding:
# Net 15 invoices had the highest late-payment rate at 51.60%.
# Net 30 invoices had a late-payment rate of 27.71%, while
# Net 60 invoices had the lowest late-payment rate at 25.02%.
# Shorter payment terms appear to be associated with more late payments.


print("\n--- Phase 9: Monthly Spending Trend ---")

# Business Question:
# Does company spending change throughout the year?

month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

monthly_spending = (
    df.groupby("month")["amount"]
      .sum()
      .reindex(month_order)
)

print("\nMonthly Spending:")
print(monthly_spending)

plt.figure(figsize=(10, 6))

monthly_spending.plot(marker="o")

plt.title("Monthly Spending Trend")
plt.xlabel("Month")
plt.ylabel("Total Spending ($)")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("charts/monthly_spending.png")

plt.show()

# Finding:
# January had the highest spending at $2,823,170.44, while
# July had the lowest spending at $1,227,358.14.
# Spending was strongest at the beginning and end of the year.


print("\n--- Phase 10: Save Clean Data ---")

df.to_csv(
    "data/clean_data.csv",
    index=False
)

print(
    "\nCapstone complete. Clean data saved to data/clean_data.csv"
)

