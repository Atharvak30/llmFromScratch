import torch.nn as nn 
import torch

class SelfAttention(nn.Module):

    def __init__(self, d_in,d_out, qkv_bias = False):

        super().__init__()

        self.W_query = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_key = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_value = nn.Linear(d_in,d_out,bias=qkv_bias)

    
    def forward(self,x):
        # x is the embedding of the word here 

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries@ keys.T
        attn_weights = torch.softmax(attn_scores/keys.shape[-1]**0.5,dim=1)
        print(attn_weights)
        context_vec = attn_weights @ values

        # returning context vectors of the batch of input embeddings
        return context_vec
    



class CausalAttention(nn.Module):

    def __init__(self, d_in,d_out,context_length,dropout, qkv_bias = False):

        super().__init__()

        self.W_query = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_key = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_value = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer('mask',torch.triu(torch.ones(context_length,context_length),diagonal=1))

    
    def forward(self,x):
        # x is the embedding of the word here 
        batch_size, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries@ keys.transpose(1,2)  # batch size is at index 0 so we want to leave it where it is

        attn_scores.masked_fill_(self.mask.bool()[:num_tokens,:num_tokens], -torch.inf)

        attn_weights = torch.softmax(attn_scores/keys.shape[-1]**0.5, dim = -1)
        attn_weights = self.dropout(attn_weights)
    
        context_vec = attn_weights @ values

        # returning context vectors of the batch of input embeddings
        return context_vec
    


class MultiHeadAttention(nn.Module):

    def __init__(self, d_in,d_out,context_length,numHeads,dropout, qkv_bias = False):

        super().__init__()

        assert(d_out%numHeads == 0) , \
        "d_out myust be divisible by numHeads"

        self.d_out = d_out
        self.numHeads = numHeads
        self.head_dim = d_out//numHeads
        self.W_query = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_key = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_value = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.out_proj = nn.Linear(d_out,d_out) # use a linear layer to learn how to combine the output of the multiple heads
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('mask',torch.triu(torch.ones(context_length,context_length),diagonal=1))

    
    def forward(self,x) :
        batch_size, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)


        keys = keys.view(batch_size,num_tokens,self.numHeads,self.head_dim) # changing how we are viewing these matrices becasue d_out is a combined view
        values = values.view(batch_size,num_tokens,self.numHeads,self.head_dim)
        queries = queries.view(batch_size,num_tokens,self.numHeads,self.head_dim)

        keys = keys.transpose(1,2) # (batch,num_tokens,numHeads,headDim) to  batch,numHeads,numTokens,head_dim)
        values = values.transpose(1,2)
        queries = queries.transpose(1,2)

        attn_scores = queries@ keys.transpose(2,3) # computes dot product for all the heads
        attn_scores.masked_fill_(self.mask.bool()[:num_tokens,:num_tokens], -torch.inf)
        attn_weights = torch.softmax(attn_scores/keys.shape[-1]**0.5, dim = -1)
        attn_weights = self.dropout(attn_weights)
        context_vec = (attn_weights @ values).transpose(1,2) # (batch,num_tokens,numHeads,headDim)
        context_vec = context_vec.contiguous().view(batch_size,num_tokens,self.d_out) # combines heads  so we can pass it onto the next layer 

        context_vec = self.out_proj(context_vec)
        return context_vec








