#!/usr/bin/env python
# coding: utf-8

# # EDA on Nintendo Games: Metacritic Scores, Generes, and Platforms

# ### Importing Libraries

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud


# ### Reading the dataset

# In[2]:


file_path = 'C:\\Users\\91908\\Downloads\\NintendoGames.csv'
df = pd.read_csv(file_path)
df.head()


# In[3]:


df.info


# ### Data Cleaning

# In[4]:


print(df.isnull().sum())


# In[5]:


games_with_missing_values = df[df.drop(columns=['title']).isnull().any(axis=1)]
games_with_missing_values


# Based on the above output, we notice that there are games without user score, meta score and esrb rating. To proceed we would need to remove all the rows with missing value.

# In[6]:


df_clean = df.dropna()
print(df_clean.isnull().sum())


# In[7]:


# check for duplicate rows
duplicates = df_clean.duplicated()

print(f"Number of duplicate rows: {duplicates.sum()}")


# In[8]:


# Rename df_clean to df
df = df_clean


# ## Data Exploration

# In[10]:


plt.figure(figsize=(10, 6))
sns.histplot(df_clean['meta_score'])
plt.title('Distribution of Meta Score')
plt.xlabel('Meta Score')
plt.ylabel('Frequency')
plt.show()


# In[11]:


plt.figure(figsize=(10, 6))
sns.histplot(df_clean['user_score'])
plt.title('Distribution of User Score')
plt.xlabel('User Score')
plt.ylabel('Frequency')
plt.show()


# ### Questions and Visualization

# 1. What are the names and data types of the columns?

# In[12]:


column_info = df.dtypes
print("Column Names and Data Types:")
print(column_info)


# 2. What are the basic summary statistics?

# In[13]:


df.describe()


# 3. Are there any categorical variables and missing values ? If so print it .

# In[14]:


# Check for categorical variables
categorical_columns = df.select_dtypes(include=['object']).columns
print("Categorical Variables:")
print(categorical_columns)

print("Missing Variables:")
print(df.isnull().sum())
# There will be no missing values as we have processed it above itself.


# 4. Are there any outliers in the data? If so use box plots, histogramsand visualize . 

# In[15]:


plt.figure(figsize=(14, 8))

# Boxplot
plt.subplot(1, 2, 1)
sns.boxplot(data=df_clean[['meta_score', 'user_score']])
plt.title('Boxplot of Meta Score and User Score')

# Histograms
plt.subplot(1, 2, 2)
sns.histplot(df_clean['meta_score'], bins=20, kde=True, color='blue', label='Meta Score')
sns.histplot(df_clean['user_score'], bins=20, kde=True, color='orange', label='User Score')
plt.title('Histograms of Meta Score and User Score')
plt.xlabel('Score')
plt.ylabel('Frequency')
plt.legend()

plt.tight_layout()
plt.show()


# 5. Is the data balanced or imbalanced? Visualize . 

# In[16]:


plt.figure(figsize=(14, 8))
sns.countplot(y='genres', data=df, order=df['genres'].value_counts().index)
plt.title('Distribution of Genres')
plt.xlabel('Count')
plt.ylabel('Genres')
plt.show()


# 9. Are there any time-based trends or patterns?

# In[17]:


games_per_year = df_clean['release_year'].value_counts().sort_index()

plt.figure(figsize=(10, 6))
games_per_year.plot(kind='line')
plt.title('Number of Games Released Each Year')
plt.xlabel('Year')
plt.ylabel('Number of Games')
plt.show()

# The data is already preprocessed above in a way to convert the date column to datetime, ignoring errors. 
# We also extracted the year from the date column


# The above graph show the number of games released each year from Ninentendo. We can see that after the 2000, there is an increase production of ninentendo game and it is conitnue in a fairly consistent rate utill 2020, which might the indicates the impact of the 2019 pandemic. 

# In[18]:


plt.figure(figsize=(10, 6))
sns.scatterplot(x='release_year', y='meta_score', data=df_clean, label='Meta Score')
sns.scatterplot(x='release_year', y='user_score', data=df_clean, label='User Score')
plt.title('Distribution of Scores Over Time')
plt.xlabel('Release Year')
plt.ylabel('Score')
plt.legend()
plt.show()

# I have already converted the user_score to the same scale as meta_score in the Data Preprocessing stage.


# The distribution of score over time has not show any particular trend. This tells that games from Ninentendo is consistent over time. However, we can see that there is an increasing number of low score time pass. This can be the result of increase release in Nintendo games. 

# 10. Are there any correlations between variables?Calculate correlations

# In[19]:


# correlation matrix between meta_score and user_score
score_correlation = df[['meta_score', 'user_score']].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(score_correlation, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap for Meta Score and User Score')
plt.show()


# 11. Which Nintendo platform has the highest number of games in the dataset?

# In[20]:


platform_counts = df['platform'].value_counts()

# Distribution of games across platforms
plt.figure(figsize=(14, 8))
sns.barplot(x=platform_counts.values, y=platform_counts.index, palette='viridis')
plt.title('Number of Games on Each Nintendo Platform')
plt.xlabel('Number of Games')
plt.ylabel('Nintendo Platform')
plt.show()

most_common_platform = platform_counts.idxmax()
num_games_most_common_platform = platform_counts.max()

print(f"The Nintendo platform with the highest number of games is {most_common_platform} with {num_games_most_common_platform} games.")


# 12. What is the distribution of game genres among Nintendo titles?

# In[21]:


plt.figure(figsize=(14, 8))
sns.countplot(y='genres', data=df_clean, order=df_clean['genres'].value_counts().index, palette='viridis')
plt.title('Distribution of Game Genres Among Nintendo Titles')
plt.xlabel('Number of Games')
plt.ylabel('Genres')
plt.show()


# 13. How has the number of Nintendo game releases changed over the years?

# In[22]:


games_per_year = df_clean['release_year'].value_counts().sort_index()

plt.figure(figsize=(10, 6))
games_per_year.plot(kind='line', marker='o', color='blue')
plt.title('Number of Nintendo Game Releases Over the Years')
plt.xlabel('Release Year')
plt.ylabel('Number of Games Released')
plt.show()


# 14. What is the average user rating for Nintendo games, and how does it vary by genre?

# In[23]:


plt.figure(figsize=(14, 8))
sns.boxplot(x='user_score', y='genres', data=df_clean, order=df_clean.groupby('genres')['user_score'].median().sort_values(ascending=False).index, palette='viridis')
plt.title('User Scores for Nintendo Games by Genre')
plt.xlabel('User Score')
plt.ylabel('Genres')
plt.show()


# In[24]:


df.columns


# 15. Are there any correlations between release year and meta score?

# In[25]:


corr = df[['meta_score', 'release_year']].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap for Meta Score and Release Year')
plt.show()

correlation_release_year_meta = df['release_year'].corr(df_clean['meta_score'])
print(f"Correlation between release year and critic ratings (Meta Score): {correlation_release_year_meta}")


# 16. Which developers have released the most games for Nintendo platforms?

# In[26]:


publishers_counts = df_clean['developers'].value_counts()
top_publishers = publishers_counts.head(10)  # You can adjust the number as needed

plt.figure(figsize=(12, 8))
top_publishers.plot(kind='barh', color='skyblue')
plt.title('Top Publishers for Nintendo Platforms by Number of Games Released')
plt.xlabel('Number of Games Released')
plt.ylabel('Publishers')
plt.show()

most_common_publisher = publishers_counts.idxmax()
num_games_most_common_publisher = publishers_counts.max()

print(f"The publisher with the highest number of games released for Nintendo platforms is {most_common_publisher} with {num_games_most_common_publisher} games.")


# 17. What is the distribution of ESRB ratings for Nintendo games?

# In[27]:


esrb_counts = df_clean['esrb_rating'].value_counts()

# Print the ESRB rating with the most games
print("ESRB Rating with most games:", esrb_counts.idxmax())
plt.figure(figsize=(10,6))
esrb_counts.plot(kind='bar')
plt.title('Distribution of Games Across Different ESRB Ratings')
plt.xlabel('ESRB Rating')
plt.ylabel('Number of Games')
plt.show()

plt.figure(figsize=(10, 10))
esrb_counts = df_clean['esrb_rating'].value_counts()
plt.pie(esrb_counts, labels=esrb_counts.index, autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
plt.title('Distribution of ESRB Ratings for Nintendo Games')
plt.show()


# 18. Do certain months or seasons tend to have more game releases?

# In[28]:


top_genres = df['genres'].value_counts().head(5).index
plt.figure(figsize=(16, 8))
for genre in top_genres:
    genre_data = df_clean[df_clean['genres'] == genre]
    release_pattern = genre_data.groupby('release_year').size()
    plt.plot(release_pattern.index, release_pattern, label=genre)

plt.title('Release Patterns Over the Years for Top Genres')
plt.xlabel('Year')
plt.ylabel('Number of Games Released')
plt.legend(title='Genres')
plt.show()


# 19. How does the Entertainment Software Rating Board (ESRB) rating impact the Meta Score and User Score of Nintendo games?

# In[29]:


# Relationship Between Scores and ESRB Rating
plt.figure(figsize=(14, 8))
sns.boxplot(x='esrb_rating', y='meta_score', data=df_clean)
plt.title('Relationship Between Meta Score and ESRB Rating')
plt.xlabel('ESRB Rating')
plt.ylabel('Meta Score')
plt.show()

plt.figure(figsize=(14, 8))
sns.boxplot(x='esrb_rating', y='user_score', data=df_clean)
plt.title('Relationship Between User Score and ESRB Rating')
plt.xlabel('ESRB Rating')
plt.ylabel('User Score')
plt.show()


# 20. Can we visualize the distribution of Metacritic scores across different genres?

# In[30]:


plt.figure(figsize=(16, 8))
sns.violinplot(x='genres', y='meta_score', data=df_clean, order=df_clean.groupby('genres')['meta_score'].median().sort_values(ascending=False).index, palette='viridis')
plt.title('Distribution of Metacritic Scores Across Different Genres')
plt.xlabel('Genres')
plt.ylabel('Meta Score (Critic Rating)')
plt.xticks(rotation=45, ha='right')  
plt.show()


# Visualize the distribution of games across various ESRB ratings.

# In[31]:


esrb_counts = df_clean['esrb_rating'].value_counts()
plt.figure(figsize=(10, 6))
esrb_counts.plot(kind='bar')
plt.title('Distribution of Games Across Different ESRB Ratings')
plt.xlabel('ESRB Rating')
plt.ylabel('Number of Games')
plt.show()


# Are there any notable trends in user scores over the years?

# In[32]:


plt.figure(figsize=(14, 8))
sns.lineplot(x='release_year', y='user_score', data=df_clean)
plt.title('User Score Trends Over the Years')
plt.xlabel('Release Year')
plt.ylabel('User Score')
plt.show()


# How does the distribution of Metacritic scores differ between different genres?

# In[33]:


plt.figure(figsize=(16, 8))
sns.boxplot(x='genres', y='meta_score', data=df_clean)
plt.title('Metacritic Scores Distribution Across Genres')
plt.xlabel('Genres')
plt.ylabel('Metacritic Score')
plt.show()


# User Score vs Meta Score Across Genres

# In[34]:


plt.figure(figsize=(14, 8))
sns.scatterplot(x='meta_score', y='user_score', hue='genres', data=df_clean)
plt.title('User Score vs Meta Score Across Genres')
plt.xlabel('Meta Score')
plt.ylabel('User Score')
plt.legend(title='Genres', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.show()


# Compute the average meta and user scores across platforms

# In[35]:


average_scores = df.groupby('platform')[['meta_score', 'user_score']].mean()
print(average_scores)


# Find the platform with the highest average meta score and user score.
# 

# In[36]:


platform_highest_meta_score = average_scores['meta_score'].idxmax()
platform_highest_user_score = average_scores['user_score'].idxmax()

print(f"Platform with the highest average meta score: {platform_highest_meta_score}")
print(f"Platform with the highest average user score: {platform_highest_user_score}")


# Visualize the distribution of platform

# In[37]:


plt.figure(figsize=(10, 6))
sns.countplot(y='platform', data=df_clean, order=df_clean['platform'].value_counts().index)
plt.title('Distribution of Platform')
plt.xlabel('Count')
plt.ylabel('Platform')
plt.show()


# In[38]:


data=df_clean['platform'].value_counts()
labels = data.index

plt.figure(figsize = (8,8))
plt.pie(data, labels = labels, autopct='%.0f%%')
plt.title('Distribution of games by platforms')

plt.show()


# ### Univariate Analysis and Distribution

# In[39]:


# Distribution of Metacritic Scores
plt.figure(figsize=(14, 8))
sns.histplot(df_clean['meta_score'], kde=True, color='skyblue')
plt.title('Distribution of Metacritic Scores')
plt.xlabel('Metacritic Score')
plt.ylabel('Frequency')
plt.show()

# Distribution of User Scores
plt.figure(figsize=(14, 8))
sns.histplot(df_clean['user_score'], kde=True, color='lightcoral')
plt.title('Distribution of User Scores')
plt.xlabel('User Score')
plt.ylabel('Frequency')
plt.show()


# ### Bivariate Analysis

# In[40]:


average_scores.plot(kind='bar', figsize=(10,6))
plt.title('Average Meta and User Scores Across Different Platforms')
plt.xlabel('Platform')
plt.ylabel('Average Score')
plt.xticks(rotation=45)
plt.legend(title='Score Type')
plt.show()


# From the above graph it shows that N64 have the highest average meta and user score among all platform that have Nintendo games, while iOS have the lowset ratings. However, the difference between the highest and lowes is small, which demonstrate that the Nientendo games have a consistent quality across platform.

# Bivariate analysis for Meta Score vs. User Score

# In[41]:


plt.figure(figsize=(10, 6))
sns.scatterplot(x='meta_score', y='user_score', data=df_clean)
plt.title('Meta Score vs. User Score')
plt.xlabel('Meta Score')
plt.ylabel('User Score')
plt.show()

correlation_meta_user = df_clean['meta_score'].corr(df_clean['user_score'])
print(f"Correlation between Meta Score and User Score: {correlation_meta_user}")


# Bivariate analysis for Meta Score and User Score by ESRB Rating

# In[42]:


plt.figure(figsize=(16, 8))
plt.subplot(1, 2, 1)
sns.boxplot(x='esrb_rating', y='meta_score', data=df_clean, palette='viridis')
plt.title('Meta Score by ESRB Rating')

plt.subplot(1, 2, 2)
sns.boxplot(x='esrb_rating', y='user_score', data=df_clean, palette='viridis')
plt.title('User Score by ESRB Rating')

plt.tight_layout()
plt.show()


# Bivariate analysis for Meta Score and User Score by Genre

# ### Multivariate Analysis

# In[43]:


sns.pairplot(df_clean[['meta_score', 'user_score']])
plt.suptitle('Pair Plot for Metacritic and User Scores', y=1.02)
plt.show()


# Relationships between three variables: Meta Score, User Score, and Release Year

# In[44]:


plt.figure(figsize=(12, 8))
sns.scatterplot(x='meta_score', y='user_score', hue='release_year', data=df_clean, palette='viridis', alpha=0.7)
plt.title('Meta Score vs. User Score with Color-coded Release Year')
plt.xlabel('Meta Score')
plt.ylabel('User Score')
plt.legend(title='Release Year', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.show()


# ### Hypothesis Testing

# Null Hypothesis (H0): There is no significant correlation between Meta Score and User Score.
# 
# Alternative Hypothesis (H1): There is a significant correlation between Meta Score and User Score.
# 

# In[45]:


np.corrcoef(df["meta_score"], df["user_score"])


# In[46]:


from scipy.stats import pearsonr

correlation, p_value = pearsonr(df_clean['meta_score'], df_clean['user_score'])

print(f"Pearson Correlation: {correlation}")
print(f"P-value: {p_value}")

plt.figure(figsize=(10, 6))
sns.scatterplot(x='meta_score', y='user_score', data=df_clean, alpha=0.7)
plt.title('Meta Score vs. User Score')
plt.xlabel('Meta Score')
plt.ylabel('User Score')
plt.show()


# The correlation is statistically significant. The p-value calculated was 3.4361881274100374 x 10-75 which is less than P < 0.05.
# As such it can be concluded that the correlation is significant and H1 is proven.
# 
# Correlation Coefficient (r): The positive value (0.63) suggests a moderate to strong positive correlation between Meta Score and User Score. As one score increases, the other tends to increase as well.
# 
# P-value: With a very low p-value, we can reject the null hypothesis and conclude that there is a significant correlation between Meta Score and User Score.

# # Findings and Insights
# 
# ## Data Cleaning and Preprocessing
# 
# - Null values were handled by removing rows with missing values.
# - The date column was converted to datetime, and the year of release was extracted.
# - User scores were scaled to the same range as Meta scores for consistency.
# 
# ## Score Distributions
# 
# - Meta Score and User Score distributions were visualized using histograms, providing insights into the spread of critical and user ratings.
# 
# ## Platform Analysis
# 
# - N64 emerged as the platform with the highest number of games in the dataset.
# - The distribution of games across different platforms was visualized.
# 
# ## Genre Distribution
# 
# - The distribution of game genres among Nintendo titles was visualized using a count plot.
# 
# ## Release Patterns Over the Years
# 
# - A line plot depicted the number of Nintendo game releases over the years, revealing an increasing trend with a notable spike around the year 2000.
# 
# ## User Scores Over Time
# 
# - A scatter plot illustrated the distribution of Meta and User Scores over time, indicating a consistent trend in game quality with a recent increase in lower scores.
# 
# ## Correlation Analysis
# 
# - The correlation heatmap revealed correlations between different variables, such as Meta Score and User Score.
# 
# ## Platform Analysis
# 
# - The distribution of games across various Nintendo platforms was visualized using a bar plot.
# 
# ## Hypothesis Testing
# 
# - A Pearson correlation test indicated a statistically significant positive correlation between Meta Score and User Score.
# 
# ## Top Developers
# 
# - Top developers releasing games for Nintendo platforms were identified through a bar plot.
# 
# ## ESRB Ratings
# 
# - The distribution of ESRB ratings for Nintendo games was visualized using a bar plot and a pie chart.
# 
# ## Release Patterns for Top Genres
# 
# - Release patterns over the years for the top genres were visualized, providing insights into the popularity of specific genres over time.
# 
# ## ESRB Impact on Scores
# 
# - Box plots showed the relationship between ESRB ratings and Meta/User Scores.
# 
# ## Genre-Specific Meta Score Distribution
# 
# - A violin plot depicted the distribution of Meta Scores across different genres.
# 
# ## Multivariate Analysis
# 
# - A pair plot and a scatter plot with color-coded release years provided a multivariate analysis of Meta Scores and User Scores.
# 

# The analysis uncovered trends, patterns, and relationships within the Nintendo games dataset, providing valuable insights into the factors influencing game scores, platform popularity, and genre preferences.
# 

# ## Thank You
# Aadhiswar P.T.
# 
# 12115002
