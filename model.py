import pandas as pd
from nltk.stem import PorterStemmer, SnowballStemmer

df = pd.read_parquet('/home/admin/Documents/projects/model/train-00000-of-00001.parquet')


print(df.columns)
print('__________')
print(df.dtypes)
print('__________')
print(df.isna().sum())
print('__________')
print(df.iloc[2])
string = df.iloc[2]
print('_______')
for i in string:
    print(i)
    print('!!!!')



en_stemmer = PorterStemmer()
ru_stemmer = SnowballStemmer('russian')
def stem(text, lang):
    if not isinstance(text, str) or not text.strip():
        return text
    
    words = text.split()
    if lang == 'en':
        stemmed_words = [en_stemmer.stem(word) for word in words]
    elif lang == 'ru':
        stemmed_words = [ru_stemmer.stem(word) for word in words]
    else:
        return text
    
    return ' '.join(stemmed_words)


df_stem = pd.DataFrame()
df_stem['eng'] = df['translation'].apply(lambda x: stem(x.get('en',''), 'en'))
df_stem['ru'] = df['translation'].apply(lambda x: stem(x.get('ru',''), 'ru'))

print(df_stem['ru'].head(3))