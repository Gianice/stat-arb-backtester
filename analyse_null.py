import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from paths import NULL_DIR

REAL = 0.21        # replace with the unrounded Sharpe from the sanity-run line


df = pd.read_csv(NULL_DIR / "null_results.csv")
fake_sharpe = df['sharpe']

p_value = np.sum(fake_sharpe > REAL + 1) / (len(fake_sharpe) + 1)
N = len(df)
print(f'1. N : {N}'
      f'2. mean_sharpe: {fake_sharpe.mean()}'
      f'3. SD sharpe : {fake_sharpe.std()}'
      f'4. min : {fake_sharpe.min()}, max: {fake_sharpe.max()}')

plt.hist(fake_sharpe, bins= 50)
plt.axvline(REAL, color='red') 
plt.xlabel('fake_sharpe')
plt.title('fake sharpe histogram')
plt.ylabel('distribution')
plt.show()

# 1. df = read null_results.csv
# 2. fake = the 'sharpe' column
# 3. print: N, mean, std, min, max of fake
# 4. p = (np.sum(fake >= REAL) + 1) / (len(fake) + 1)
#    print N and p
# 5. print mean annual_turnover of the fake runs, next to the real 116
# 6. histogram:
#    plt.hist(fake, bins=...)
#    plt.axvline(REAL, color='red')      <- the real result
#    labels and title, then #    plt.axvline(REAL, color='red')      <- the real result and plt.show()