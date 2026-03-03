import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Making the plots look nicer (gpt recommended this for me)
plt.style.use('seaborn-v0_8')

# ----------------------------------------------------------------------
# PART 1: Understanding the data
# ----------------------------------------------------------------------

print("\n*** Let's explore the COVID-19 dataset ***\n")

covid_data = pd.read_csv('country_wise_latest.csv')

# Basic info about the dataset
print(f"We have data for {covid_data.shape[0]} different places")
print(f"And there are {covid_data.shape[1]} pieces of information for each place")

# Quick look at what each column means
print("\nHere's what all those columns are about:")
print("- Country/Region: Which country or area we're talking about")
print("- Confirmed: Total COVID cases found")
print("- Deaths: People who passed away from COVID")
print("- Recovered: People who got better")
print("- Active: People currently sick")
print("- New cases: Recent infections")
print("- New deaths: Recent fatalities")
print("- New recovered: Recent recoveries")
print("- Deaths / 100 Cases: How deadly the virus has been (per 100 cases)")
print("- Recovered / 100 Cases: Recovery success rate")
print("- Deaths / 100 Recovered: Death rate among recovered")
print("- Confirmed last week: Cases from previous week")
print("- 1 week change: Change in cases")
print("- 1 week % increase: Percentage change")
print("- WHO Region: Which WHO region the country belongs to")

# ----------------------------------------------------------------------
# PART 2: Cleaning things up
# ----------------------------------------------------------------------

print("\n\n*** Time to clean up the data ***")

# Checking for empty spots
missing_info = covid_data.isnull().sum()
if missing_info.sum() > 0:
    print("Found some missing values:")
    for col in missing_info[missing_info > 0].index:
        print(f"  - {col}: {missing_info[col]} missing")
    # If there were missing values, we'd fill them
    print("\n(If there were missing numbers, we'd fill with middle values)")
    print("(If there were missing text, we'd use the most common one)")
else:
    print("Great! No missing data found.")

# Looking for duplicates
duplicate_count = covid_data.duplicated().sum()
if duplicate_count > 0:
    print(f"\nFound {duplicate_count} duplicate rows")
else:
    print("\nNo duplicate entries - that's good!")

# ----------------------------------------------------------------------
# PART 3: Adding some useful calculations
# ----------------------------------------------------------------------

print("\n\n*** Creating some helpful calculations ***")

# Using numpy for calculations
confirmed_array = np.array(covid_data['Confirmed'], dtype=np.float64)
deaths_array = np.array(covid_data['Deaths'], dtype=np.float64)
recovered_array = np.array(covid_data['Recovered'], dtype=np.float64)
active_array = np.array(covid_data['Active'], dtype=np.float64)

# The idea of these caculation was from gpt but I coded them ;)
covid_data['Fatality_Rate'] = covid_data['Deaths'] / covid_data['Confirmed']
covid_data['Recovery_Success'] = covid_data['Recovered'] / covid_data['Confirmed']
covid_data['Still_Sick_Pct'] = covid_data['Active'] / covid_data['Confirmed']

print("Added these calculations:")
print("- Fatality_Rate: Deaths divided by total cases")
print("- Recovery_Success: Recovered divided by total cases")
print("- Still_Sick_Pct: Active cases as percentage of total")

# ----------------------------------------------------------------------
# PART 4: Exploratory analysis
# ----------------------------------------------------------------------

print("\n\n*** What do the numbers tell us? ***")

# Basic number summary
print("\nQuick number summary:")
print(f"Total countries with data: {len(covid_data)}")

# Looking at really big numbers
biggest_cases = covid_data.nlargest(5, 'Confirmed')
print("\nCountries with most total cases:")
for i, row in enumerate(biggest_cases.itertuples(), 1):
    print(f"  {i}. {row[1]}: {row[2]:,} cases")

# Checking death rates - using numpy for median calculation
fatality_rate_array = np.array(covid_data['Fatality_Rate'])
median_fatality = np.nanmedian(fatality_rate_array) * 100
print(f"\nTypical fatality rate (median): {median_fatality:.2f}%")

# Worst hit places by fatality rate
worst_fatality = covid_data.nlargest(3, 'Fatality_Rate')
print("\nPlaces with highest fatality rates:")
for place in worst_fatality.itertuples():
    print(f"  - {place[1]}: {place.Fatality_Rate*100:.1f}%")

# Best recovery rates
best_recovery = covid_data.nlargest(3, 'Recovery_Success')
print("\nPlaces with best recovery rates:")
for place in best_recovery.itertuples():
    print(f"  - {place[1]}: {place.Recovery_Success*100:.1f}%")

# Grouping by WHO regions
print("\n\nLooking at WHO regions:")
region_groups = covid_data.groupby('WHO Region')
for region, group in region_groups:
    total_cases = np.sum(group['Confirmed'])
    total_deaths = np.sum(group['Deaths'])
    avg_fatality = (total_deaths / total_cases * 100) if total_cases > 0 else 0
    print(f"\n{region}:")
    print(f"  Countries: {len(group)}")
    print(f"  Total cases: {total_cases:,}")
    print(f"  Average fatality: {avg_fatality:.2f}%")

# ----------------------------------------------------------------------
# PART 5: Making charts (Visualizations)
# ----------------------------------------------------------------------

print("\n\n*** Creating visualizations ***")
print("(This will open separate windows with charts)")

# ==================== WINDOW 1 ====================
print("\nOpening Window 1: Top Cases and Top Deaths...")

fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig1.suptitle('COVID-19: Top Cases and Deaths', fontsize=14, fontweight='bold')

# Chart 1: Top 10 countries by cases
top_cases = covid_data.nlargest(10, 'Confirmed')
ax1.barh(top_cases['Country/Region'], top_cases['Confirmed'], color='tomato')
ax1.set_title('Most Cases Overall')
ax1.set_xlabel('Number of Cases')
ax1.invert_yaxis()

# Chart 2: Top 10 by deaths
top_deaths = covid_data.nlargest(10, 'Deaths')
ax2.barh(top_deaths['Country/Region'], top_deaths['Deaths'], color='darkred')
ax2.set_title('Most Deaths')
ax2.set_xlabel('Number of Deaths')
ax2.invert_yaxis()

plt.tight_layout()
plt.show()

# ==================== WINDOW 2 ====================
print("\nOpening Window 2: Fatality Rates and Case vs Death Relationship...")

fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig2.suptitle('COVID-19: Fatality Analysis', fontsize=14, fontweight='bold')

# Chart 3: Fatality rate distribution - using numpy for calculations
fatality_rates = covid_data['Fatality_Rate'] * 100
ax1.hist(fatality_rates, bins=30, edgecolor='black', color='skyblue')
ax1.set_title('How Common Are Different Fatality Rates?')
ax1.set_xlabel('Fatality Rate (%)')
ax1.set_ylabel('Number of Countries')
middle_rate = np.nanmedian(fatality_rates)
ax1.axvline(middle_rate, color='red', linestyle='--', 
           label=f'Middle value: {middle_rate:.2f}%')
ax1.legend()

# Chart 4: Cases vs Deaths relationship - using numpy arrays for plotting
confirmed_log = np.log10(np.array(covid_data['Confirmed']) + 1)
deaths_log = np.log10(np.array(covid_data['Deaths']) + 1)
ax2.scatter(confirmed_log, deaths_log, 
           alpha=0.5, color='purple', s=20)
ax2.set_title('Relationship: Cases vs Deaths')
ax2.set_xlabel('Total Cases (log scale)')
ax2.set_ylabel('Total Deaths (log scale)')

plt.tight_layout()
plt.show()

# ==================== WINDOW 3 ====================
print("\nOpening Window 3: Regional Distribution and Recovery Analysis...")

fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig3.suptitle('COVID-19: Regional and Recovery Analysis', fontsize=14, fontweight='bold')

# Chart 5: Cases by WHO region - using numpy for calculations
region_totals = covid_data.groupby('WHO Region')['Confirmed'].sum()
region_values = np.array(region_totals.values)
ax1.pie(region_values, labels=region_totals.index, 
       autopct='%1.1f%%', colors=['#ff9999','#66b3ff','#99ff99',
                                 '#ffcc99','#c2c2f0','#ffb3e6'])
ax1.set_title('Where Are Most Cases?')

# Chart 6: Recovery vs Fatality - using numpy arrays
recovery_array = np.array(covid_data['Recovery_Success'] * 100)
fatality_array = np.array(covid_data['Fatality_Rate'] * 100)
ax2.scatter(recovery_array, fatality_array,
           alpha=0.6, color='forestgreen', s=15)
ax2.set_title('Recovery Success vs Fatality Rate')
ax2.set_xlabel('Recovery Success (%)')
ax2.set_ylabel('Fatality Rate (%)')

plt.tight_layout()
plt.show()

# ==================== WINDOW 4 ====================
print("\nOpening Window 4: Weekly Growth Analysis...")

fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig4.suptitle('COVID-19: Weekly Growth Analysis', fontsize=14, fontweight='bold')

# Chart 7: Distribution of weekly changes - using numpy
weekly_changes = np.array(covid_data['1 week % increase'])
ax1.hist(weekly_changes, bins=30, edgecolor='black', color='lightgreen')
ax1.set_title('Weekly Growth Rates')
ax1.set_xlabel('Percentage Growth This Week')
ax1.set_ylabel('Number of Countries')
middle_growth = np.nanmedian(weekly_changes)
ax1.axvline(middle_growth, color='red', linestyle='--',
            label=f'Middle: {middle_growth:.1f}%')
ax1.legend()

# Chart 8: Fastest growing places
fast_growth = covid_data.nlargest(8, '1 week % increase')
bars = ax2.barh(fast_growth['Country/Region'], 
               fast_growth['1 week % increase'], 
               color='orange')
ax2.set_title('Fastest Growing This Week')
ax2.set_xlabel('Weekly Growth (%)')
ax2.invert_yaxis()

# Adding numbers to bars
for bar in bars:
    width = bar.get_width()
    ax2.text(width + 5, bar.get_y() + bar.get_height()/2,
            f'{width:.0f}%', va='center', fontsize=9)

plt.tight_layout()
plt.show()

# ----------------------------------------------------------------------
# PART 6: What we learned (Final conclusion)
# ----------------------------------------------------------------------

print("\n\n*** What did we discover? ***")
print("\nKey Findings:")
print("1. The pandemic hits different places very differently")
print("2. Some places have way more cases than others")
print("3. Fatality rates vary a lot - from under 1% to over 25%")
print("4. Most places are seeing growth, but at different speeds")
print("5. Recovery rates are generally good in many countries")

print("\nInteresting Stuff:")
# Using numpy for max calculations
max_fatality = np.nanmax(fatality_rate_array) * 100
max_recovery = np.nanmax(np.array(covid_data['Recovery_Success'])) * 100
median_weekly = np.nanmedian(weekly_changes)

print(f"- Yemen stands out with {max_fatality:.1f}% fatality rate")
print(f"- Qatar does really well with {max_recovery:.1f}% recovery")
print(f"- Typical weekly growth is around {median_weekly:.1f}%")

# Count places with negative growth 
negative_growth_count = np.sum(weekly_changes < 0)
print(f"- {negative_growth_count} places actually saw cases drop this week")

print("\nThe Americas region has the most total cases")
print("Africa has some places with concerning fatality rates")
print("Overall, it shows how differently countries experience the pandemic")

print("\n--- Analysis complete ---")

# {  I would to add that I used the help of AI to         }
# {  fix some bugs and problems in my original code       }
# {  also to undestand some concepts in the data          }
# {  you provide that I found confusing                   }
# {  And this small (and good looking) comment was for    }
# {  the sake of "the scientific honesty and credibility" }
# {           -----Ghanem Abderrahmane-----               }