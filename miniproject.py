import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from statsmodels.stats.proportion import proportion_effectsize
from statsmodels.stats.power import NormalIndPower

base = pd.read_csv(r'C:\Users\dungt\Downloads\data\baseline_users.csv')
beta = pd.read_csv(r'C:\Users\dungt\Downloads\data\beta_optin.csv')
ab = pd.read_csv(r'C:\Users\dungt\Downloads\data\ab_test.csv')

#STEP 0: EDA

print(base.head())
print(base.shape)
print(base.info())
print(base.describe())
print(base.isna().sum())
print(base[base['order_value'].isna()]["converted"].value_counts())

device_pct = base['device'].value_counts(normalize=True) * 100
device_pct.plot.bar(
    title='Customer distribution by Device',
    xlabel='Device',
    ylabel='Percentage %'
)
plt.xticks(rotation=0)
plt.show()

customer_pct = base['customer_type'].value_counts(normalize=True) * 100
customer_pct.plot.bar(
    title='Customer distribution by Customer Type',
    xlabel='Customer Type',
    ylabel='Percentage %'
)
plt.xticks(rotation=0)
plt.show()

print("Mean: ", base['order_value'].mean())
print("Median: ", base['order_value'].median())
# It often indicates a right-skewed distribution, where a small number of high values pull the mean upward.

base['order_value'].plot.hist(bins=30, figsize=(8,5))
plt.title('Distribution of Order Value')
plt.xlabel('Order Value')
plt.ylabel('Frequency')
plt.show()

base.boxplot(
    column='order_value',
    by='device',
    figsize=(8,5)
)
plt.title('Order Value by Device')
plt.suptitle("")
plt.xlabel('Device')
plt.ylabel('Order Value')
plt.show()

print(base.groupby('converted')['sessions'].agg(['count', 'mean', 'median','std']))

#STEP 1: BASELINE

baseline_cr = base['converted'].mean()
print("Overall Conversion Rate:", baseline_cr)

print("Conversion Rate by Device and Customer Type:", base.groupby(['device', 'customer_type'])['converted'].agg(['size','mean']))

# STEP 2: CONFOUNDING VARIABLES

print(beta.head())
print(beta.groupby('checkout')['converted'].agg(['size', 'mean']))
print(beta.groupby(['customer_type', 'checkout'])['converted'].agg(['size', 'mean']))
print(pd.crosstab(beta['checkout'],beta['customer_type'], normalize='index') * 100)
# So customer type is a confounding variable because the conversion rate differs significantly between customer types, and the distribution of checkout methods also varies by customer type.

#STEP 3: A/B TEST DESIGN
mde = 0.2
target_cr = baseline_cr + mde 
effect_size = proportion_effectsize(baseline_cr, target_cr) #identify the difference between the two proportions
power_analysis = NormalIndPower()
sample_size = power_analysis.solve_power(
    effect_size=effect_size,
    power=0.8,
    alpha=0.05,
    ratio=1,
    alternative='two-sided'
)

sample_size = int(np.ceil(sample_size))
total_sample = sample_size * 2
print('Baseline CR:', round(baseline_cr, 4))
print('Target CR:', round(target_cr, 4))
print('Effect Size:', round(effect_size, 4))
print('Sample Size per Group:', sample_size)
print('Total Required Sample Size:', total_sample)
print(base.head())

sample_frac = total_sample/len(base)
print('Sample Fraction:', round(sample_frac, 4))

if total_sample > len(base):
    raise ValueError('Not enough users in the dataset!')

sampled = (
    base.groupby(
        ['device', 'customer_type'], 
        group_keys=False
    )
    .sample(
        frac=sample_frac,
        random_state=42
    )
    .copy()
)
print('Total sampled users:', len(sampled))

#Check sample distribution
sample_distribution = (
    sampled.groupby(['device', 'customer_type']).size().reset_index(name='sample_users')
)
sample_distribution['percentage'] = sample_distribution['sample_users'] / len(sampled) * 100
print(sample_distribution)

sampled['variant'] = np.where(
    sampled.groupby(
        ['device', 'customer_type']
    ).cumcount().to_numpy() % 2 == 0,
    'control',
    'treatment'
)
print(sampled.groupby('variant').size())
print(sampled.groupby(
    ['device', 'customer_type', 'variant']
).size()
)

#STEP 4: A/B TEST EVALUATION

print(ab.head())
print(ab.info())
print(ab.isna().sum())
print(ab['variant'].value_counts())
print(ab['converted'].value_counts())

summary = ab.groupby('variant')['converted'].agg(['size', 'sum'])
summary.columns = ['visitors', 'conversions']
summary['conversion_rate'] = round(summary['conversions'] / summary['visitors'] * 100, 4)
print(summary)

actual_users = ab['variant'].value_counts()
sample_check = pd.DataFrame({
    'actual_users': actual_users,
    'required_users': sample_size
})
sample_check['sufficient'] = (sample_check['actual_users'] >= sample_check['required_users'])
print(sample_check)

segment_count = pd.crosstab(
    [ab['device'], ab['customer_type'], ab['variant']],
    ab['variant']
)
print(segment_count)
conversion_rate_a = 0.093
conversion_rate_b = 0.0124
relative_uplift = 0.0314
z_score = 5.2102
p_value = 0.0000
std_error = 0.005687

ci_95_lower = (conversion_rate_b - conversion_rate_a) - 1.96 * std_error
ci_95_upper = (conversion_rate_b - conversion_rate_a) + 1.96 * std_error
print(f"95% Confidence Interval: ({ci_95_lower}, {ci_95_upper})")

#STEP 5: SEGMENT ANALYSIS

segment_summary = (
    ab.groupby(
        ['device', 'customer_type', 'variant']
    )['converted']
    .agg(['size', 'sum'])
    .reset_index()
)

segment_summary.columns = [
    'device',
    'customer_type',
    'variant',
    'visitors',
    'conversions'
]

segment_summary['conversion_rate'] = round(segment_summary['conversions'] / segment_summary['visitors'] * 100, 4)

print(segment_summary)