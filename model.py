import pandas as pd
import nltk
import torch
import transformers
from transformers import AutoTokenizer, AutoModel
from nltk.stem import PorterStemmer, SnowballStemmer
nltk.download('punkt')

df = pd.read_parquet('/home/admin/Documents/projects/model/train-00000-of-00001.parquet')
model_name = "bert-base-multilingual-cased"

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
    
    return "<SOS>"+' '.join(stemmed_words)+"<EOS>"



df_stem = pd.DataFrame()
df_stem['eng'] = df['translation'].apply(lambda x: stem(x.get('en',''), 'en'))
df_stem['ru'] = df['translation'].apply(lambda x: stem(x.get('ru',''), 'ru'))

print(df_stem['ru'].head(3))

stem_tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
VOCAB_SIZE = len(stem_tokenizer)
PAD_IDX = stem_tokenizer.pad_token_id



class Encode(torch.nn.Module):
    def __init__(self, tokenizer, embedding_dim, hidden_dim, num_layers=2, dropout=0.3):
        super(Encode, self).__init__()
        self.vocab_size = len(tokenizer)
        self.hidden_dim = hidden_dim
        self.num_layers=num_layers
        self.tokenizer=tokenizer

        self.embedding = torch.nn.Embedding(
            self.vocab_size,
            embedding_dim,
            padding_idx=tokenizer.pad_token_id
        )
        
        self.gru = torch.nn.GRU(
            input_size = embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc_hidden = torch.nn.Linear(hidden_dim*2, hidden_dim)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.embedding(src)
        embedded = self.dropout(embedded)

        outputs, hidden = self.gru(embedded)

        hidden = hidden.view(self.num_layers, 2, -1, self.hidden_dim)
        hidden = torch.tanh(self.fc_hidden(hidden.sum(dim=1)))
        
        return outputs, hidden
    
    def tokenize(self, sentences, max_length=128):
        encoded = self.tokenizer(
            sentences,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )

EMBEDDING_DIM = 256
HIDDEN_DIM = 512
NUM_LAYERS = 2
DROPOUT = 0.3

encoder = Encode(
    tokenizer=stem_tokenizer,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
)

english_sentences = [
    "Hello, how are you today?",
    "The quick brown fox jumps over the lazy dog",
    "Artificial intelligence is transforming the world"
]

input_ids, attention_mask = encoder.tokenizer(english_sentences, max_length=32)
print('==========encoded_succesfully==========')
print(f'input_ids {input_ids.shape}')
print(f'attention_mask {attention_mask.shape}')
print(f'vocab size {encoder.vocab_size}')
print('=======================================')