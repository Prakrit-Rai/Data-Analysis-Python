import pandas as pd

# Reading the CSV file into a DataFrame
# Specifying data types for certain columns to ensure consistent string formatting
data = pd.read_csv(
    "Customer Service_Requests_from_2010_to_Present.csv",
    dtype={
        "Ferry Direction": str,          # Forcing 'Ferry Direction' column to be treated as string
        "Ferry Terminal Name": str       # Forcing 'Ferry Terminal Name' column to be treated as string
    }
)

# Generating summary statistics for all numeric columns in the dataset
data.describe()

# Printing a heading message
print("Summary Statistics:")

# Displaying summary of the DataFrame including column names, non-null counts, data types, etc
data.info()

# Setting the format to match how dates are written in the dataset
date_format = "%m/%d/%Y %I:%M:%S %p"

# Converting 'Created Date' column to datetime using the given format
# Using 'coerce' to turn wrong formats into NaT (missing dates)
data['Created Date'] = pd.to_datetime(data['Created Date'], format=date_format, errors='coerce')

# Converting 'Closed Date' column to datetime in the same way
data['Closed Date'] = pd.to_datetime(data['Closed Date'], format=date_format, errors='coerce')

# Creating a new column that shows how long it took to close each request
data['Request_Closing_Time'] = data['Closed Date'] - data['Created Date']

# Printing message and showing updated data types of selected columns
print("Updated Data Types:")
print(data[['Created Date', 'Closed Date', 'Request_Closing_Time']].dtypes)

# Making a list of columns that are to be dropped
irrelevant_cols = [
    'Agency Name', 'Incident Address', 'Street Name', 'Cross Street 1', 'Cross Street 2',
    'Intersection Street 1', 'Intersection Street 2', 'Address Type', 'Park Facility Name',
    'Park Borough', 'School Name', 'School Number', 'School Region', 'School Code',
    'School Phone Number', 'School Address', 'School City', 'School State', 'School Zip',
    'School Not Found', 'School or Citywide Complaint', 'Vehicle Type', 'Taxi Company Borough',
    'Taxi Pick Up Location', 'Bridge Highway Name', 'Bridge Highway Direction', 'Road Ramp',
    'Bridge Highway Segment', 'Garage Lot Name', 'Ferry Direction', 'Ferry Terminal Name',
    'Landmark', 'X Coordinate (State Plane)', 'Y Coordinate (State Plane)', 'Due Date',
    'Resolution Action Updated Date', 'Community Board', 'Facility Type', 'Location'
]

# Dropping all the columns listed above
data.drop(columns=irrelevant_cols, inplace=True)

# Removing all rows that have any missing (NaN) values
clean_data = data.dropna()

# Printing the shape of the data after removing missing values
print("Data shape after removing missing values:", clean_data.shape)

# Looping through each column in the cleaned data
for col in clean_data.columns:
    # Printing the column name
    print(f"COLUMN: {col}")
    
    # Printing all unique values in the column
    print(clean_data[col].unique())
    
    # Printing a separator line for better readability
    print("-" * 60)
    
# Creating a new DataFrame to store summary statistics of numeric columns
summary_stats = pd.DataFrame({
    'Sum': clean_data.sum(numeric_only=True),                  # Calculating total for each numeric column
    'Mean': clean_data.mean(numeric_only=True),                # Calculating average
    'Standard Deviation': clean_data.std(numeric_only=True),   # Measuring spread of data
    'Skewness': clean_data.skew(numeric_only=True),            # Checking how data is skewed (left or right)
    'Kurtosis': clean_data.kurt(numeric_only=True)             # Checking the "peakedness" of the data
})

# Printing the summary statistics
print("Summary Statistics:")
summary_stats


import matplotlib.pyplot as plt

# Calculating and printing the correlation between numeric columns
corr_mat = clean_data.corr(numeric_only=True)
print(corr_mat)

# Plotting a heatmap to show how strongly the numeric columns are related
plt.figure(figsize=(8, 6))
plt.imshow(corr_mat, cmap='coolwarm', interpolation='nearest')
plt.title("Correlation Heatmap")
plt.colorbar(label='Correlation')

# Setting the labels for x and y axes
labels = corr_mat.columns
plt.xticks(range(len(labels)), labels)
plt.yticks(range(len(labels)), labels)
plt.show()

from scipy.stats import f_oneway, chi2_contingency

# Removing rows with any missing values
clean_data = data.dropna()

# Converting 'Created Date' and 'Closed Date' columns to datetime format
data['Created Date'] = pd.to_datetime(data['Created Date'])
data['Closed Date'] = pd.to_datetime(data['Closed Date'])

# Calculating how long each request took to close
data['Request_Closing_Time'] = data['Closed Date'] - data['Created Date']

# Changing the time difference to string so I can extract days, hours, minutes, and seconds
data['Request_Closing_Time'] = data['Request_Closing_Time'].astype(str)

# Extracting days, hours, minutes, and seconds using regex pattern and converting them to float
data[['days', 'hours', 'minutes', 'seconds']] = data['Request_Closing_Time'].str.extract(
    r'(\d+)\s+days\s+(\d+):(\d+):(\d+)').astype(float)

# Calculating total time in hours by converting all time parts into hours
data['Total_Hours'] = (
    data['days'] * 24 +
    data['hours'] +
    data['minutes'] / 60 +
    data['seconds'] / 3600
)

# Setting the size of the plot
plt.figure(figsize=(10, 6))

# Plotting a horizontal bar chart of the top 10 most common complaint types
data['Complaint Type'].value_counts().head(10).plot(kind='barh', color='seagreen')

# Adding title and label to the chart
plt.title("Highest 10 Types of Complaint")
plt.xlabel("Number of Complaints")

# Reversing the y-axis to show the most frequent complaint at the top
plt.gca().invert_yaxis()

# Displaying the plot
plt.show()

# Calculating average request closing time for each borough
avg_time_borough = data.groupby('Borough')['Total_Hours'].mean().sort_values(ascending=False)

# Setting the size of the boxplot
plt.figure(figsize=(10, 6))

# Creating a boxplot for total request closing hours by borough
# I'm collecting 'Total_Hours' data for each borough in the sorted order of avg_time_borough
plt.boxplot(
    [data[data['Borough'] == b]['Total_Hours'] for b in avg_time_borough.index],
    tick_labels=avg_time_borough.index  
)

# Adding title and y-axis label
plt.title("Closing Time by Borough")
plt.ylabel("Hours")

# Displaying the plot
plt.show()

# Grouping the data by Complaint Type and Borough, then calculating the average closing time
grouped = data.groupby(['Complaint Type', 'Borough'])['Total_Hours'].mean().unstack()

# Plotting a horizontal bar chart for the top 10 complaint types across boroughs
grouped.head(10).plot(kind='barh', figsize=(12, 8), colormap='tab20')

# Adding title and x-axis label
plt.title("Average Closing Time per Complaint Type by Borough")
plt.xlabel("Average Hours")

# Adding a legend to show which color represents which borough
plt.legend(title="Borough")

# Displaying the plot
plt.show()

# Getting the top 5 most frequent complaint types
top_complaints = data['Complaint Type'].value_counts().head(5).index

# Creating a list of Total_Hours for each top complaint type to compare them
anova_groups = [data[data['Complaint Type'] == comp]['Total_Hours'] for comp in top_complaints]

# Performing one-way ANOVA test to check if average closing times differ across complaint types
f_stat, p_val = f_oneway(*anova_groups)

# Printing the ANOVA test results
print("ANOVA Test - Complaint Type vs Avg Response Time")
print("F-statistic:", f_stat)
print("p-value:", p_val)

# Interpreting the result based on p-value
if p_val < 0.05:
    print("Reject H0: Significant difference in average closing times among complaint types.")
else:
    print("Fail to Reject H0: No significant difference.")

# Creating a contingency table to count how many times each complaint type occurs in each borough
contingency_table = pd.crosstab(data['Complaint Type'], data['Borough'])

# Running the Chi-Square test to check if complaint type and borough are related
chi2, p_val, dof, _ = chi2_contingency(contingency_table)

# Printing the results of the Chi-Square test
print("\nChi-Square Test - Complaint Type vs Borough")
print("Chi2 Statistic:", chi2)
print("p-value:", p_val)

# Interpreting the result based on p-value
if p_val < 0.05:
    print("Reject H0: Complaint type is associated with borough.")
else:
    print("Fail to Reject H0: No significant relationship.")
