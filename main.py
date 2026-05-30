import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

data = yf.download('EURUSD=X', start='2010-01-01', end='2024-01-01')
data['log_return'] = np.log(data['Close'] / data['Close'].shift(1))
data.dropna(inplace=True)


from hmmlearn import hmm

returns = data['log_return'].values.reshape(-1, 1)

model = hmm.GaussianHMM(n_components=2, covariance_type='full', n_iter=1000, random_state=42)
model.fit(returns)

hidden_states = model.predict(returns)

import collections
print(collections.Counter(hidden_states))

for i in range(2):
    mask = hidden_states == i
    print(f'Regime {i}:')
    print(f'  Mean return: {data["log_return"][mask].mean():.6f}')
    print(f'  Volatility:  {data["log_return"][mask].std():.6f}')
    print(f'  Days: {mask.sum()}')
    print()


plt.figure(figsize=(15,5))
plt.plot(data.index, data['log_return'], color='grey', alpha=0.5, linewidth=0.5)
plt.fill_between(data.index, data['log_return'].min(), data['log_return'].max(), 
                 where=(hidden_states==1), color='red', alpha=0.3, label='Turbulent')
plt.legend()
plt.title('EURUSD Returns with HMM Regimes')
plt.show()


data['regime'] = hidden_states