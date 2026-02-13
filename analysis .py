#!/usr/bin/env python
# coding: utf-8

# ## Methodology
- Loaded Bitcoin Fear/Greed Index and Hyperliquid historical trader data  
- Parsed timestamps and aligned both datasets at daily granularity  
- Engineered daily trader metrics: PnL, win rate, trade frequency, average trade size  
- Analyzed performance and behavior across sentiment regimes  
- Segmented traders by trade size and activity 
# In[39]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)


# In[2]:


sentiment = pd.read_csv("fear_greed_index.csv")
trades = pd.read_csv("historical_data.csv")

print("Sentiment Shape:", sentiment.shape)
print("Trades Shape:", trades.shape)


# In[3]:


sentiment.head()


# In[4]:


trades.head()


# In[24]:


# Ensure sentiment Date is datetime
sentiment['Date'] = pd.to_datetime(sentiment['Date'])
sentiment['Date'] = sentiment['Date'].dt.normalize()

# Ensure trades Date is datetime
trades['Timestamp IST'] = pd.to_datetime(trades['Timestamp IST'], dayfirst=True, errors='coerce')
trades['Date'] = trades['Timestamp IST'].dt.normalize()


# In[25]:


trades = trades[['Account',
                 'Side',
                 'Size Tokens',
                 'Size USD',
                 'Timestamp IST',
                 'Closed PnL',
                 'Start Position']]


# In[26]:


trades['Timestamp IST'] = pd.to_datetime(
    trades['Timestamp IST'],
    dayfirst=True,
    errors='coerce'
)

trades['Date'] = trades['Timestamp IST'].dt.normalize()


# In[27]:


trades[['Timestamp IST','Date']].head()


# In[20]:


merged = trades.merge(sentiment, on='Date', how='left')
merged.head()


# In[22]:


sentiment.columns


# In[28]:


merged[['Date','Closed PnL','Sentiment']].head()


# In[29]:


merged['Win'] = np.where(merged['Closed PnL'] > 0, 1, 0)


# In[30]:


daily = merged.groupby(['Account','Date','Sentiment']).agg(
    Daily_PnL = ('Closed PnL','sum'),
    Trades_Per_Day = ('Closed PnL','count'),
    Avg_Size_USD = ('Size USD','mean'),
    Win_Rate = ('Win','mean')
).reset_index()

daily.head()


# In[31]:


daily.groupby('Sentiment')[['Daily_PnL','Win_Rate']].mean()


# In[41]:


import os
os.makedirs("outputs/charts", exist_ok=True)


# In[42]:


import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
sns.boxplot(data=daily, x='Sentiment', y='Daily_PnL')
plt.xticks(rotation=45)
plt.title("Daily Trader PnL Across Market Sentiment")
plt.tight_layout()
plt.savefig("outputs/charts/pnl_by_sentiment.png")
plt.show()


# In[33]:


daily.groupby('Sentiment')[['Trades_Per_Day','Avg_Size_USD']].mean()


# In[35]:


daily.groupby('Sentiment')[['Daily_PnL','Win_Rate','Trades_Per_Day','Avg_Size_USD']].mean().round(2)


# In[43]:


plt.figure(figsize=(8,5))
sns.boxplot(data=daily, x='Sentiment', y='Win_Rate')
plt.xticks(rotation=45)
plt.title("Win Rate Across Market Sentiment")
plt.tight_layout()
plt.savefig("outputs/charts/winrate_by_sentiment.png")
plt.show()


# In[37]:


daily['Leverage_Proxy'] = daily['Avg_Size_USD']

daily['Size_Segment'] = pd.qcut(daily['Leverage_Proxy'], 2,
                                labels=['Low Size','High Size'])

daily['Freq_Segment'] = pd.qcut(daily['Trades_Per_Day'], 2,
                                labels=['Low Freq','High Freq'])


# In[38]:


daily.groupby(['Size_Segment','Sentiment'])['Daily_PnL'].mean().round(2)


# ## Key Insights
1. High-size traders significantly outperform low-size traders during Fear and Extreme Fear regimes, indicating better ability to exploit panic-driven inefficiencies.

2. Low-size traders perform relatively better during Greed and Extreme Greed days but suffer sharp performance deterioration during Fear periods.

3. High-size traders exhibit more stable profitability across all sentiment regimes, suggesting superior risk management compared to low-size traders.
# ## Strategy Recommendations
1. During Fear/Extreme Fear days, prioritize capital allocation to high-size traders and restrict exposure for low-size traders.

2. During Greed/Extreme Greed days, allow controlled participation from low-size traders while maintaining strict risk controls.
# In[ ]:




