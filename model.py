import pandas as pd
import nltk
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import transformers
from transformers import AutoTokenizer, AutoModel
from nltk.stem import PorterStemmer, SnowballStemmer
nltk.download('punkt')

df = pd.read_parquet('/home/admin/Documents/projects/model/train-00000-of-00001.parquet')
model_name = "bert-base-multilingual-cased"
EMBEDDING_DIM = 256
HIDDEN_DIM = 512
NUM_LAYERS = 2
DROPOUT = 0.3
MAX_LENGTH = 128
TEACHER_FORCING_RATIO = 0.5


print('===============')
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
print('================')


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
print('Проверка')
print(df_stem['ru'].head(3))
print('Проверка завершена')



tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
VOCAB_SIZE = len(tokenizer)
PAD_IDX = tokenizer.pad_token_id



class Encoder(torch.nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout, pad_idx):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers=num_layers

        self.embedding = torch.nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_idx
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
        hidden = torch.tanh(self.fc_hidden(
            torch.cat([hidden[:, 0], hidden[:, 1]], dim=-1)
        ))
        
        return outputs, hidden
    
    def tokenize(self, sentences, max_length=128):
        encoded = self.tokenizer(
            sentences,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim*3, hidden_dim)
        self.v = nn.Linear(hidden_dim,1,bias=False)

    def forward(self, hidden, encoder_outputs):
        src_len = encoder_outputs.shape[1]
        hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)
        energy = torch.tanh(self.attn(torch.cat([hidden, encoder_outputs], dim=-1)))
        attention = self.v(energy).squeeze(2)
        return torch.softmax(attention, dim=1)


class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout, pad_idx):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        self.attention = Attention(hidden_dim)
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_idx
        )
        self.gru = nn.GRU(
            input_size=embedding_dim + hidden_dim * 2,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc_out = nn.Linear(hidden_dim * 3 + embedding_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt_token, hidden, encoder_outputs):
        tgt_token = tgt_token.unsqueeze(1)
        embedded = self.dropout(self.embedding(tgt_token))
 
        # Attention считается по последнему слою hidden
        attn_weights = self.attention(hidden[-1], encoder_outputs)  
        attn_weights = attn_weights.unsqueeze(1)                   
        context = torch.bmm(attn_weights, encoder_outputs)          
 
        gru_input = torch.cat([embedded, context], dim=-1)     
        output, hidden = self.gru(gru_input, hidden)        
 
        prediction = self.fc_out(
            torch.cat([output, context, embedded], dim=-1)
        ).squeeze(1) 
 
        return prediction, hidden, attn_weights.squeeze(1)


class seq2seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt, teacher_forcing_ratio=TEACHER_FORCING_RATIO):
        batch_size = src.shape[0]
        tgt_len = tgt.shape[1]
 
        outputs = torch.zeros(batch_size, tgt_len, self.decoder.vocab_size).to(self.device)
 
        encoder_outputs, hidden = self.encoder(src)
        input_token = tgt[:, 0]
 
        for t in range(1, tgt_len):
            output, hidden, _ = self.decoder(input_token, hidden, encoder_outputs)
            outputs[:, t] = output
            use_teacher = np.random() < teacher_forcing_ratio
            input_token = tgt[:, t] if use_teacher else output.argmax(dim=-1)
 
        return outputs

def tokenize_batch(setnences, max_length=MAX_LENGTH):
    encoded = tokenizer(
        setnences,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors='pt'
    )
    return encoded['input_ids'], encoded['attention_mask']



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'device: {device}')

encoder = Encoder(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT, PAD_IDX)
decoder = Decoder(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT, PAD_IDX)
model = seq2seq(encoder, decoder, device).to(device)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'Параметров в модели: {total_params:,}')

english_sentences = [
    "Hello, how are you today?",
    "The quick brown fox jumps over the lazy dog",
    "Artificial intelligence is transforming the world"
]
 
input_ids, attention_mask = tokenize_batch(english_sentences, max_length=32)
input_ids = input_ids.to(device)
 
print('========== encoded successfully ==========')
print(f'input_ids shape:      {input_ids.shape}')
print(f'attention_mask shape: {attention_mask.shape}')
print(f'vocab size:           {VOCAB_SIZE}')
print('==========================================')
 
# Прогон через энкодер
with torch.no_grad():
    enc_outputs, enc_hidden = encoder(input_ids)
    print(f'encoder outputs: {enc_outputs.shape}')
    print(f'encoder hidden:  {enc_hidden.shape}')


def translate(sentence, max_length=50):
    model.eval()
    with torch.no_grad():
        input_ids, _ = tokenize_batch(sentence, max_length=max_length)
        input_ids = input_ids.to(device)

        enc_outputs, enc_hidden = encoder(input_ids)

        sos_token_id = tokenizer.cls_token_id
        eos_token_id = tokenizer.sep_token_id

        input_token = torch.tensor([sos_token_id]).to(device)
        translated_tokens = []
        dec_hidden = enc_hidden

        for _ in range(max_length):
            output, dec_hidden, _ = decoder(input_token, dec_hidden, enc_outputs)
            pred_token = output.argmax(dim=-1)

            if pred_token.item() == eos_token_id:
                break

            translated_tokens.append(pred_token.item())
            input_token = pred_token

        result = tokenizer.decode(translated_tokens, skip_special_tokens=True)
        return result

class TranslationDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, tokenizer, max_length=128):
        self.data = dataframe.dropna().reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        src = self.data.iloc[idx]['eng']
        tgt = self.data.iloc[idx]['ru']

        src_enc = self.tokenizer(src, padding=self.max_length, truncation=True, max_length=self.max_length, return_tensors='pt')
        tgt_enc = self.tokenizer(tgt, padding=self.max_length, truncation=True, max_length=self.max_length, return_tensors='pt')

        return (
            src_enc['input_ids'].squeeze(0),
            tgt_enc['input_ids'].squeeze(0)
        )

def train(model, dataloader, optimizer, criterion, clip=1.0):
    model.train()
    epoch_loss=0

    for i, (src, tgt) in enumerate(dataloader):
        scr, tgt = src.to(device), tgt.to(device)
        
        optimizer.zero_grad()
        output = model(src, tgt)

        output = output[:, 1:].reshape(-1, decoder.vocab_size)
        tgt = tgt[:, 1:].reshape(-1)
        loss = criterion(output, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

        optimizer.step()
        epoch_loss += loss.item()

        if i % 100 == 0:
            print(f'  Batch {i}/{len(dataloader)} | Loss: {loss.item():.4f}')

    return epoch_loss / len(dataloader)

BATCH_SIZE = 32
N_EPOCHS = 10
LEARNING_RATE = 0.001

dataset = TranslationDataset(df_stem, tokenizer)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

best_loss = float('inf')

for epoch in range(N_EPOCHS):
    print(f'\nEpoch {epoch+1}/{N_EPOCHS}')
    train_loss = train(model, dataloader, optimizer, criterion)
    print(f'Train Loss: {train_loss:.4f}')

    if train_loss < best_loss:
        best_loss = train_loss
        torch.save(model.state_dict(), 'best_model.pt')
        print('  ✓ Модель сохранена')

    print(f'  Перевод: {translate("Hello nigga, suck my balls")}')