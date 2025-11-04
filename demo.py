import pandas as pd
pd.set_option('display.max_columns', 100)

df =pd.read_csv('master_data.csv')
print(df.head(10))