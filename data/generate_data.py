import os
import numpy as np
import pandas as pd

def generate_credit_dataset(num_records=5000, seed=42):
    """
    Generates a highly realistic synthetic credit scoring dataset.
    """
    np.random.seed(seed)
    
    # 1. Age: Uniform distribution from 18 to 75
    age = np.random.randint(18, 76, size=num_records)
    
    # 2. Income: Log-normal distribution to represent real income disparity
    # Median around $55k, standard range $15k to $250k+
    income = np.random.lognormal(mean=10.9, sigma=0.55, size=num_records).round(-2)
    # Apply some floor and ceiling for realism
    income = np.clip(income, 12000, 350000)
    
    # 3. Employment Status: Depends slightly on age
    employment_opts = ['Salaried', 'Self-Employed', 'Unemployed', 'Retired']
    employment_probs = [0.65, 0.20, 0.10, 0.05]
    
    employment_status = []
    for a in age:
        if a > 65:
            # High probability of being retired if older than 65
            probs = [0.10, 0.05, 0.05, 0.80]
        elif a < 23:
            # High probability of being unemployed/student if very young
            probs = [0.35, 0.05, 0.55, 0.05]
        else:
            probs = employment_probs
        
        status = np.random.choice(employment_opts, p=probs)
        employment_status.append(status)
    
    employment_status = np.array(employment_status)
    
    # 4. Home Ownership: Depends slightly on age and income
    home_opts = ['Rent', 'Mortgage', 'Own']
    home_ownership = []
    for i, a in zip(income, age):
        if a < 25 or i < 30000:
            probs = [0.80, 0.15, 0.05]
        elif i > 120000:
            probs = [0.15, 0.55, 0.30]
        else:
            probs = [0.40, 0.45, 0.15]
        
        ownership = np.random.choice(home_opts, p=probs)
        home_ownership.append(ownership)
    
    home_ownership = np.array(home_ownership)
    
    # 5. Length of Credit History (Years): Correlated with Age
    credit_history = []
    for a in age:
        max_history = max(0.5, a - 18)
        history = np.random.uniform(0.5, min(max_history, 40))
        credit_history.append(round(history, 1))
    credit_history = np.array(credit_history)
    
    # 6. Credit Card Limit: Dependent on income and credit history length
    # A multiplier from 0.05 to 0.40 based on history
    limit_multiplier = 0.05 + 0.35 * (1 - np.exp(-credit_history / 8.0)) + np.random.normal(0, 0.03, num_records)
    limit_multiplier = np.clip(limit_multiplier, 0.05, 0.50)
    credit_limit = (income * limit_multiplier).round(-2)
    credit_limit = np.clip(credit_limit, 500, 75000)
    
    # 7. Credit Card Balance (and resulting Utilization Rate)
    # Higher utilization for lower incomes or higher unemployment
    base_util = np.random.beta(a=2, b=5, size=num_records) # Mode around 20-30%
    for idx in range(num_records):
        if employment_status[idx] == 'Unemployed':
            base_util[idx] += np.random.uniform(0.2, 0.5)
        elif income[idx] < 30000:
            base_util[idx] += np.random.uniform(0.1, 0.3)
    
    credit_utilization = np.clip(base_util, 0.0, 1.0)
    cc_balance = (credit_limit * credit_utilization).round(2)
    credit_utilization = (cc_balance / credit_limit).round(4) # Re-calculate precise utilization
    
    # 8. Total Outstanding Debt (CC balance + auto/personal/student loans + mortgage)
    # Mortgages only for 'Mortgage' home ownership status
    total_debt = cc_balance.copy()
    for idx in range(num_records):
        # Auto or personal loan
        if np.random.random() < 0.6:
            total_debt[idx] += np.random.uniform(5000, 35000)
        # Mortgage if they are paying a mortgage
        if home_ownership[idx] == 'Mortgage':
            total_debt[idx] += np.random.uniform(80000, min(300000, income[idx] * 4))
    
    total_debt = total_debt.round(2)
    
    # 9. Savings Balance: Correlated with income, ownership, and credit utilization (savers have lower utilization)
    savings_base = np.random.lognormal(mean=7.5, sigma=1.2, size=num_records)
    savings = []
    for idx in range(num_records):
        inc = income[idx]
        util = credit_utilization[idx]
        mult = 0.01 + 0.25 * (1 - util) * (0.2 if employment_status[idx] == 'Unemployed' else 1.0)
        save_val = inc * mult * np.random.uniform(0.2, 1.5)
        if home_ownership[idx] == 'Own':
            save_val += np.random.uniform(5000, 30000)
        savings.append(round(max(0.0, save_val), 2))
    
    savings = np.array(savings)
    
    # 10. Missed Payments in Last 2 Years (Delinquency History)
    # Driven heavily by credit utilization, employment status, and savings
    missed_payments = []
    for idx in range(num_records):
        util = credit_utilization[idx]
        emp = employment_status[idx]
        save = savings[idx]
        
        # Base rate
        lambda_val = 0.1
        if util > 0.8:
            lambda_val += 1.5
        elif util > 0.5:
            lambda_val += 0.6
            
        if emp == 'Unemployed':
            lambda_val += 0.8
        if save < 1000:
            lambda_val += 0.5
        elif save > 20000:
            lambda_val = max(0.0, lambda_val - 0.4)
            
        # Draw from Poisson distribution
        missed = np.random.poisson(lam=lambda_val)
        missed_payments.append(min(missed, 8)) # Cap at 8
    
    missed_payments = np.array(missed_payments)
    
    # 11. Previous Defaults (Major Red Flag)
    prev_defaults = []
    for idx in range(num_records):
        missed = missed_payments[idx]
        prob = 0.02
        if missed >= 3:
            prob = 0.40
        elif missed >= 1:
            prob = 0.10
        
        default = np.random.binomial(n=1, p=prob)
        prev_defaults.append(default)
        
    prev_defaults = np.array(prev_defaults)
    
    # 12. Calculate Ground Truth Creditworthiness (1 = Creditworthy / Low Risk, 0 = Non-Creditworthy / High Risk)
    # Define a latent score representing financial health
    # Low score means high default probability
    # We will build a complex score formula
    dti = total_debt / income
    
    latent_score = (
        0.5 * (income / 50000.0) 
        - 4.0 * credit_utilization 
        - 3.5 * dti
        - 1.8 * missed_payments
        - 4.0 * prev_defaults
        + 1.2 * np.log1p(savings / 1000.0)
        + 0.5 * np.log1p(credit_history)
        - 1.0 * (employment_status == 'Unemployed').astype(float)
        - 0.5 * (home_ownership == 'Rent').astype(float)
        + 0.8 * (employment_status == 'Salaried').astype(float)
        + np.random.normal(0, 1.2, size=num_records) # Real-world noise
    )
    
    # Sigmoid function to convert latent score to default probability
    prob_default = 1.0 / (1.0 + np.exp(latent_score)) # Score lower -> prob higher
    # Class label: 1 = Creditworthy (Low default probability), 0 = Non-Creditworthy (High default probability)
    # Threshold at 0.5 default probability
    creditworthy = (prob_default < 0.42).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'CustomerID': np.arange(10001, 10001 + num_records),
        'Age': age,
        'Annual_Income': income,
        'Employment_Status': employment_status,
        'Home_Ownership': home_ownership,
        'Credit_History_Length_Yrs': credit_history,
        'Credit_Card_Limit': credit_limit,
        'Credit_Card_Balance': cc_balance,
        'Total_Outstanding_Debt': total_debt,
        'Savings_Balance': savings,
        'Missed_Payments_2Yr': missed_payments,
        'Previous_Defaults': prev_defaults,
        'Creditworthy': creditworthy
    })
    
    return df

if __name__ == '__main__':
    print("Generating synthetic credit dataset...")
    df = generate_credit_dataset(5000)
    
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    csv_path = os.path.join('data', 'credit_data.csv')
    df.to_csv(csv_path, index=False)
    
    print(f"Dataset saved successfully to: {csv_path}")
    print(f"Dataset shape: {df.shape}")
    print("\nClass distribution (Creditworthy vs. Non-Creditworthy):")
    print(df['Creditworthy'].value_counts(normalize=True))
    print("\nSummary of features:")
    print(df.describe().T[['mean', 'min', 'max']])
