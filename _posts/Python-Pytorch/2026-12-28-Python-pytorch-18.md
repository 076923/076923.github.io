---
layout: post
title: "Python Pytorch 강좌 : 제 18강 - 트랜스포머(Transformer)"
tagline: "Python PyTorch Transformer"
image: /assets/images/pytorch.webp
tags: ['PyTorch']
keywords: Python, Python Pytorch, Pytorch Transformer, Pytorch Attention, scaled_dot_product_attention, Pytorch MultiheadAttention, key_padding_mask, attn_mask, generate_square_subsequent_mask, Positional Encoding, TransformerEncoderLayer, TransformerEncoder, Pytorch Embedding
ref: Python-PyTorch
category: Python
permalink: /posts/Python-pytorch-18/
comments: true
toc: true
---

## 트랜스포머(Transformer)

[순환 신경망(Recurrent Neural Network)][17강]은 시퀀스를 앞에서부터 한 토큰씩 처리하며 은닉 상태를 갱신합니다. 이전 시점의 계산이 끝나야 다음 시점을 계산할 수 있으므로 병렬로 처리하기 어렵고, 멀리 떨어진 토큰의 정보는 여러 단계를 거치며 약해집니다.

`트랜스포머(Transformer)`는 순환 구조 없이 `어텐션(Attention)`만으로 시퀀스를 처리합니다. 모든 토큰이 다른 모든 토큰을 한 번에 참조하므로 시퀀스 전체를 병렬로 계산할 수 있고, 거리와 관계없이 한 단계 만에 정보를 주고받습니다. 어텐션의 원리는 [어텐션 이론][NLP-5강]에서, 트랜스포머의 구조는 [트랜스포머 이론][NLP-6강]에서 자세히 다루었으며, 이번 강좌에서는 PyTorch가 제공하는 모듈로 트랜스포머를 구현하는 방법을 다룹니다.

이번 강좌에서는 어텐션 연산부터 멀티 헤드 어텐션, 마스크, 위치 인코딩, 인코더 순서로 각 구성 요소의 입력과 출력을 확인한 다음, 숫자 시퀀스를 **정렬하는 모델**을 만들어 학습합니다.

<br>
<br>

## 스케일드 닷-프로덕트 어텐션(Scaled Dot-Product Attention)

{% highlight Python %}

import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
q = torch.randn(2, 4, 8)
k = torch.randn(2, 4, 8)
v = torch.randn(2, 4, 8)

scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
weights = torch.softmax(scores, dim=-1)
manual = weights @ v

output = F.scaled_dot_product_attention(q, k, v)

print(scores.shape, weights.shape, manual.shape)
print(weights[0].sum(dim=-1))
print(torch.allclose(manual, output, atol=1e-6))

{% endhighlight %}

**결과**
:    
torch.Size([2, 4, 4]) torch.Size([2, 4, 4]) torch.Size([2, 4, 8])<br>
tensor([1.0000, 1.0000, 1.0000, 1.0000])<br>
True<br>
<br>

어텐션은 `쿼리(Query)`, `키(Key)`, `값(Value)` 세 텐서로 계산합니다. 예제의 텐서는 `[배치 크기, 시퀀스 길이, 차원]` 형태로, 배치 2개에 토큰 4개, 토큰마다 8차원 벡터를 가집니다.

먼저 쿼리와 키의 내적으로 토큰 사이의 `점수(Score)`를 계산합니다. `k.transpose(-2, -1)`로 키의 마지막 두 차원을 바꾸어 행렬 곱을 하면, 쿼리 4개와 키 4개의 모든 쌍에 대한 점수가 담긴 `[2, 4, 4]` 형태의 텐서가 됩니다. 이 점수를 차원의 제곱근 $$ \sqrt{d_k} $$로 나누는 이유는, 차원이 클수록 내적 값의 분산이 커져 소프트맥스가 한쪽으로 쏠리기 때문입니다.

점수에 마지막 차원 기준으로 소프트맥스를 적용하면 `어텐션 가중치(Attention Weight)`가 됩니다. 결과의 두 번째 줄처럼 각 쿼리의 가중치는 합이 1이며, 이 가중치로 값 벡터를 가중 평균한 것이 어텐션의 출력입니다.

`F.scaled_dot_product_attention(query, key, value)`는 이 과정을 하나의 함수로 계산합니다. 결과의 세 번째 줄처럼 직접 계산한 값과 같으며, 실행 환경에 따라 메모리를 적게 쓰는 최적화된 구현을 자동으로 선택하므로 직접 계산하는 것보다 빠릅니다.

- Tip : `F.scaled_dot_product_attention`은 어텐션 가중치를 반환하지 않고 출력만 반환합니다. 가중치를 확인해야 한다면 직접 계산하거나, 다음에 다룰 `nn.MultiheadAttention`을 사용합니다.

<br>
<br>

## 멀티 헤드 어텐션(Multi-Head Attention)

{% highlight Python %}

import torch
from torch import nn

torch.manual_seed(0)
attention = nn.MultiheadAttention(embed_dim=16, num_heads=4, batch_first=True)

x = torch.randn(2, 5, 16)
output, weights = attention(x, x, x)

print(output.shape)
print(weights.shape)
print(sum(p.numel() for p in attention.parameters()))

output, weights = attention(x, x, x, average_attn_weights=False)
print(weights.shape)

{% endhighlight %}

**결과**
:    
torch.Size([2, 5, 16])<br>
torch.Size([2, 5, 5])<br>
1088<br>
torch.Size([2, 4, 5, 5])<br>
<br>

`멀티 헤드 어텐션(Multi-Head Attention)`은 입력을 여러 개의 `헤드(Head)`로 나누어 각각 어텐션을 계산한 다음, 결과를 이어 붙여 하나로 합칩니다. 헤드마다 서로 다른 관계에 주목할 수 있어, 하나의 어텐션보다 다양한 정보를 담을 수 있습니다.

`nn.MultiheadAttention(embed_dim, num_heads, batch_first)`로 멀티 헤드 어텐션 계층을 생성합니다. `embed_dim`은 입력 벡터의 차원이고, `num_heads`는 헤드의 수입니다. 각 헤드는 `embed_dim / num_heads` 차원을 담당하므로, `embed_dim`은 `num_heads`로 나누어떨어져야 합니다. 예제에서는 16차원을 4개의 헤드가 4차원씩 나누어 계산합니다.

`batch_first=True`로 지정하면 입력과 출력을 `[배치 크기, 시퀀스 길이, 차원]` 형태로 사용합니다. 기본값은 `False`이며, 이때는 `[시퀀스 길이, 배치 크기, 차원]` 형태를 사용하므로 주의합니다.

순전파에는 쿼리, 키, 값을 차례대로 입력합니다. 예제처럼 셋 모두에 같은 텐서를 넣으면 시퀀스가 자기 자신을 참조하는 `셀프 어텐션(Self-Attention)`이 됩니다. 반환값은 출력과 어텐션 가중치이며, 출력은 입력과 같은 형태입니다. 어텐션 가중치는 기본적으로 **모든 헤드의 평균**인 `[배치 크기, 쿼리 길이, 키 길이]` 형태로 반환되고, `average_attn_weights=False`로 지정하면 헤드별 가중치가 `[배치 크기, 헤드 수, 쿼리 길이, 키 길이]` 형태로 반환됩니다.

매개변수는 1,088개입니다. 입력을 쿼리, 키, 값으로 바꾸는 가중치 $$ 16 \times 48 $$과 편향 48개, 헤드의 결과를 합치는 출력 계층의 가중치 $$ 16 \times 16 $$과 편향 16개를 더한 값입니다. 헤드의 수를 바꾸어도 전체 차원은 같으므로 매개변수의 수는 달라지지 않습니다.

<br>
<br>

## 마스크(Mask)

{% highlight Python %}

import torch
from torch import nn

torch.manual_seed(0)
attention = nn.MultiheadAttention(embed_dim=16, num_heads=4, batch_first=True)
x = torch.randn(2, 4, 16)

padding_mask = torch.tensor([
    [False, False, False, False],
    [False, False, True, True],
])
with torch.no_grad():
    _, weights = attention(x, x, x, key_padding_mask=padding_mask)
print(weights[1].round(decimals=3))

causal_mask = nn.Transformer.generate_square_subsequent_mask(4)
print(causal_mask)
with torch.no_grad():
    _, weights = attention(x, x, x, attn_mask=causal_mask)
print(weights[0].round(decimals=3))

{% endhighlight %}

**결과**
:    
tensor([[0.5410, 0.4590, 0.0000, 0.0000],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0.4640, 0.5360, 0.0000, 0.0000],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0.5510, 0.4490, 0.0000, 0.0000],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0.4570, 0.5430, 0.0000, 0.0000]])<br>
tensor([[0., -inf, -inf, -inf],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0., 0., -inf, -inf],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0., 0., 0., -inf],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0., 0., 0., 0.]])<br>
tensor([[1.0000, 0.0000, 0.0000, 0.0000],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0.3030, 0.6970, 0.0000, 0.0000],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0.2490, 0.2650, 0.4860, 0.0000],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0.2330, 0.1820, 0.2930, 0.2920]])<br>
<br>

어텐션은 기본적으로 모든 토큰이 모든 토큰을 참조합니다. 그러나 참조하면 안 되는 위치가 있다면 `마스크(Mask)`로 해당 위치의 가중치를 0으로 만듭니다. 마스크는 소프트맥스를 적용하기 전에 점수를 $$ -\infty $$로 바꾸는 방식으로 동작하며, $$ e^{-\infty} = 0 $$이므로 그 위치의 가중치가 0이 됩니다.

`패딩 마스크(Padding Mask)`는 길이가 다른 시퀀스를 한 배치로 묶을 때 사용합니다. 짧은 시퀀스의 뒤를 의미 없는 `패딩(Padding)` 토큰으로 채워 길이를 맞추는데, 이 토큰이 어텐션에 섞이지 않도록 가려야 합니다. `key_padding_mask`에 `[배치 크기, 키 길이]` 형태의 불리언 텐서를 입력하며, **`True`인 위치를 무시**합니다. 예제의 두 번째 시퀀스는 뒤의 두 토큰을 패딩으로 지정했으므로, 결과처럼 모든 쿼리가 앞의 두 토큰에만 가중치를 나누어 줍니다.

`인과 마스크(Causal Mask)`는 각 토큰이 **자신과 그 앞의 토큰만** 참조하도록 합니다. 다음 토큰을 예측하는 모델이 학습 중에 정답인 뒤쪽 토큰을 미리 보지 못하게 하는 것으로, [트랜스포머 이론][NLP-6강]에서 다룬 디코더의 마스크드 셀프 어텐션에 사용됩니다. `nn.Transformer.generate_square_subsequent_mask(크기)`는 대각선 위쪽이 $$ -\infty $$이고 나머지가 0인 정사각 행렬을 생성하며, 이를 `attn_mask`에 입력합니다. 결과처럼 첫 번째 토큰은 자기 자신에게만 가중치 1을 주고, 마지막 토큰은 네 토큰 모두를 참조합니다.

- Tip : `key_padding_mask`처럼 불리언 마스크는 `True`가 가리는 위치이고, `generate_square_subsequent_mask`처럼 실수 마스크는 점수에 **더해지는 값**입니다. 두 형식을 섞어 쓰면 경고가 발생하거나 의도와 다르게 동작할 수 있으므로, 한 모델 안에서는 같은 형식으로 맞추는 것이 좋습니다.

<br>
<br>

## 위치 인코딩(Positional Encoding)

{% highlight Python %}

import math
import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


pos = PositionalEncoding(d_model=8)
print(pos.pe.shape)
print(pos.pe[:3].round(decimals=3))
print([name for name, _ in pos.named_parameters()], [name for name, _ in pos.named_buffers()])
print(pos(torch.zeros(2, 5, 8)).shape)

{% endhighlight %}

**결과**
:    
torch.Size([500, 8])<br>
tensor([[ 0.0000,&nbsp;&nbsp;1.0000,&nbsp;&nbsp;0.0000,&nbsp;&nbsp;1.0000,&nbsp;&nbsp;0.0000,&nbsp;&nbsp;1.0000,&nbsp;&nbsp;0.0000,&nbsp;&nbsp;1.0000],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[ 0.8410,&nbsp;&nbsp;0.5400,&nbsp;&nbsp;0.1000,&nbsp;&nbsp;0.9950,&nbsp;&nbsp;0.0100,&nbsp;&nbsp;1.0000,&nbsp;&nbsp;0.0010,&nbsp;&nbsp;1.0000],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[ 0.9090, -0.4160,&nbsp;&nbsp;0.1990,&nbsp;&nbsp;0.9800,&nbsp;&nbsp;0.0200,&nbsp;&nbsp;1.0000,&nbsp;&nbsp;0.0020,&nbsp;&nbsp;1.0000]])<br>
[] ['pe']<br>
torch.Size([2, 5, 8])<br>
<br>

어텐션은 토큰의 순서를 고려하지 않습니다. 입력 토큰의 순서를 바꾸면 출력의 순서도 똑같이 바뀔 뿐, 각 토큰의 출력 값은 그대로입니다. 그러므로 순서가 중요한 데이터라면 각 위치를 나타내는 벡터를 토큰 벡터에 **더해** 위치 정보를 넣어 주어야 하며, 이를 `위치 인코딩(Positional Encoding)`이라 합니다.

예제는 [트랜스포머 이론][NLP-6강]에서 다룬 사인과 코사인 함수의 위치 인코딩을 구현한 것입니다. 위치 $$ pos $$와 차원 번호 $$ i $$에 대해 짝수 차원에는 $$ \sin(pos / 10000^{2i/d}) $$를, 홀수 차원에는 $$ \cos(pos / 10000^{2i/d}) $$를 저장합니다. `div_term`은 $$ 1 / 10000^{2i/d} $$를 계산한 것으로, 지수와 로그를 이용해 계산하면 큰 거듭제곱을 직접 계산하지 않아도 됩니다.

결과의 두 번째 줄에서 위치 0의 벡터는 사인 값이 모두 0, 코사인 값이 모두 1입니다. 위치가 1, 2로 커질수록 앞쪽 차원은 빠르게, 뒤쪽 차원은 천천히 값이 바뀌므로, 위치마다 서로 다른 벡터가 만들어집니다.

위치 인코딩은 학습하지 않는 고정된 값이므로 `register_buffer`로 등록합니다. `버퍼(Buffer)`는 매개변수가 아니어서 최적화 함수가 갱신하지 않지만, `model.to(device)`로 모델과 함께 장치를 옮기고 `state_dict`에도 저장됩니다. 결과의 네 번째 줄처럼 `pe`는 매개변수 목록에는 없고 버퍼 목록에만 있습니다.

순전파에서는 미리 계산해 둔 최대 길이 500의 표에서 입력 길이만큼 잘라 더합니다. `self.pe[: x.size(1)]`의 형태는 `[시퀀스 길이, 차원]`이며, 브로드캐스팅으로 배치의 모든 시퀀스에 같은 위치 벡터가 더해집니다.

- Tip : 위치 벡터를 `nn.Embedding(최대 길이, 차원)`으로 만들어 학습하는 `학습 가능한 위치 임베딩(Learned Positional Embedding)`도 널리 쓰입니다. 구현은 더 간단하지만, 학습할 때보다 긴 시퀀스는 처리할 수 없습니다.

<br>
<br>

## 트랜스포머 인코더(Transformer Encoder)

{% highlight Python %}

import torch
from torch import nn

torch.manual_seed(0)
layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=True)
encoder = nn.TransformerEncoder(layer, num_layers=2)

x = torch.randn(3, 7, 32)
padding_mask = torch.zeros(3, 7, dtype=torch.bool)
padding_mask[2, 5:] = True

output = encoder(x, src_key_padding_mask=padding_mask)
print(output.shape)
print(sum(p.numel() for p in layer.parameters()))
print(sum(p.numel() for p in encoder.parameters()))
print(encoder.layers[0])

{% endhighlight %}

**결과**
:    
torch.Size([3, 7, 32])<br>
8544<br>
17088<br>
TransformerEncoderLayer(<br>
&nbsp;&nbsp;(self_attn): MultiheadAttention(<br>
&nbsp;&nbsp;&nbsp;&nbsp;(out_proj): NonDynamicallyQuantizableLinear(in_features=32, out_features=32, bias=True)<br>
&nbsp;&nbsp;)<br>
&nbsp;&nbsp;(linear1): Linear(in_features=32, out_features=64, bias=True)<br>
&nbsp;&nbsp;(dropout): Dropout(p=0.1, inplace=False)<br>
&nbsp;&nbsp;(linear2): Linear(in_features=64, out_features=32, bias=True)<br>
&nbsp;&nbsp;(norm1): LayerNorm((32,), eps=1e-05, elementwise_affine=True, bias=True)<br>
&nbsp;&nbsp;(norm2): LayerNorm((32,), eps=1e-05, elementwise_affine=True, bias=True)<br>
&nbsp;&nbsp;(dropout1): Dropout(p=0.1, inplace=False)<br>
&nbsp;&nbsp;(dropout2): Dropout(p=0.1, inplace=False)<br>
)<br>
<br>

`nn.TransformerEncoderLayer`는 트랜스포머 인코더 블록 하나를 구현한 계층입니다. 결과처럼 멀티 헤드 셀프 어텐션(`self_attn`), 두 개의 선형 계층으로 이루어진 피드포워드 신경망(`linear1`, `linear2`), 두 개의 층 정규화(`norm1`, `norm2`)와 드롭아웃으로 구성되며, 각 하위 층에는 잔차 연결이 적용됩니다.

`d_model`은 토큰 벡터의 차원, `nhead`는 헤드의 수, `dim_feedforward`는 피드포워드 신경망의 은닉 차원, `dropout`은 드롭아웃 비율입니다. `dim_feedforward`의 기본값은 2048로 작은 모델에는 지나치게 크므로, 보통 `d_model`의 4배 정도로 지정합니다. 활성화 함수의 기본값은 `ReLU`이며, `activation="gelu"`로 바꿀 수 있습니다.

`nn.TransformerEncoder(encoder_layer, num_layers)`는 인코더 블록을 `num_layers`개 쌓습니다. 이때 입력한 계층을 **복사해서** 쌓으므로, 각 블록은 서로 다른 가중치를 가집니다. 결과에서 블록 하나의 매개변수는 8,544개이고, 두 개를 쌓은 인코더의 매개변수는 정확히 두 배인 17,088개입니다.

인코더의 출력은 입력과 같은 `[배치 크기, 시퀀스 길이, d_model]` 형태이며, 각 토큰의 벡터는 시퀀스의 다른 토큰들을 참조해 **문맥이 반영된 벡터**로 바뀝니다. 패딩이 있다면 `src_key_padding_mask`에 앞에서 다룬 패딩 마스크를 입력합니다.

- Tip : `norm_first=True`로 지정하면 하위 층에 들어가기 전에 정규화하는 `Pre-LN` 구조가 됩니다. 기본값인 `Post-LN`보다 학습이 안정적이어서, 층을 많이 쌓거나 학습률을 높게 쓸 때 유리합니다.

<br>
<br>

## 데이터 세트

이번 강좌에서는 0부터 9까지의 숫자 10개로 이루어진 시퀀스를 입력받아, **오름차순으로 정렬한 시퀀스**를 출력하는 모델을 만듭니다. 입력이 `[1, 7, 5, 3, 4, 4, 4, 1, 2, 8]`이라면 정답은 `[1, 1, 2, 3, 4, 4, 4, 5, 7, 8]`입니다.

정렬은 단순해 보이지만, 각 위치의 정답을 구하려면 **시퀀스 전체를 비교**해야 합니다. 세 번째 위치의 정답은 세 번째 입력과 관계없이, 전체에서 세 번째로 작은 값이기 때문입니다. 그러므로 모든 토큰이 서로를 참조하는 어텐션의 동작을 확인하기에 적합하며, 데이터를 무작위로 생성할 수 있어 별도의 파일도 필요하지 않습니다.

모델은 입력의 각 위치마다 0부터 9까지 10개 범주 중 하나를 예측하는 **토큰 단위 분류** 문제로 학습합니다. 정확도는 위치별로 맞힌 비율인 `토큰 정확도`와, 10개 위치를 모두 맞혀 시퀀스 전체가 정답과 같은 비율인 `시퀀스 정확도` 두 가지로 측정합니다.

<br>
<br>

## 메인 코드

{% highlight Python %}

import math
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class SortTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=64, nhead=4, num_layers=2, use_position=True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position = PositionalEncoding(d_model) if use_position else nn.Identity()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embedding(x) * math.sqrt(self.embedding.embedding_dim)
        x = self.position(x)
        x = self.encoder(x)
        return self.fc(x)


def make_dataset(n, length, vocab_size):
    x = torch.randint(0, vocab_size, (n, length))
    y, _ = torch.sort(x, dim=1)
    return TensorDataset(x, y)


def evaluate(model, dataloader, device):
    model.eval()
    token_correct, seq_correct, tokens, seqs = 0, 0, 0, 0
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x).argmax(dim=-1)
            token_correct += (pred == y).sum().item()
            seq_correct += (pred == y).all(dim=1).sum().item()
            tokens += y.numel()
            seqs += len(y)
    return token_correct / tokens, seq_correct / seqs


def train(use_position, epochs=20):
    torch.manual_seed(42)
    model = SortTransformer(vocab_size, use_position=use_position).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(1, epochs + 1):
        model.train()
        cost = 0.0
        for x, y in train_dataloader:
            x = x.to(device)
            y = y.to(device)

            output = model(x)
            loss = criterion(output.reshape(-1, vocab_size), y.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            cost += loss.item()

        cost = cost / len(train_dataloader)
        if epoch % 5 == 0:
            token_acc, seq_acc = evaluate(model, test_dataloader, device)
            print(f"Epoch : {epoch:2d}, Cost : {cost:.4f}, Token : {token_acc:.4f}, Sequence : {seq_acc:.4f}")
    return model


device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
vocab_size, length = 10, 10

torch.manual_seed(0)
train_dataset = make_dataset(10000, length, vocab_size)
test_dataset = make_dataset(1000, length, vocab_size)
train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=256)

print("[위치 인코딩 사용]")
model = train(use_position=True)
print("[위치 인코딩 미사용]")
no_position = train(use_position=False)

x, y = test_dataset[0]
with torch.no_grad():
    model.eval()
    no_position.eval()
    print(x.tolist())
    print(y.tolist())
    print(model(x.unsqueeze(0).to(device)).argmax(dim=-1).squeeze(0).tolist())
    print(no_position(x.unsqueeze(0).to(device)).argmax(dim=-1).squeeze(0).tolist())

{% endhighlight %}

**결과**
:    
[위치 인코딩 사용]<br>
Epoch :&nbsp;&nbsp;5, Cost : 0.3467, Token : 0.9874, Sequence : 0.8990<br>
Epoch : 10, Cost : 0.2349, Token : 0.9923, Sequence : 0.9290<br>
Epoch : 15, Cost : 0.2032, Token : 0.9973, Sequence : 0.9780<br>
Epoch : 20, Cost : 0.1703, Token : 0.9940, Sequence : 0.9460<br>
[위치 인코딩 미사용]<br>
Epoch :&nbsp;&nbsp;5, Cost : 1.8191, Token : 0.2709, Sequence : 0.0000<br>
Epoch : 10, Cost : 1.8073, Token : 0.2747, Sequence : 0.0000<br>
Epoch : 15, Cost : 1.8039, Token : 0.2687, Sequence : 0.0000<br>
Epoch : 20, Cost : 1.8010, Token : 0.2695, Sequence : 0.0000<br>
[1, 7, 5, 3, 4, 4, 4, 1, 2, 8]<br>
[1, 1, 2, 3, 4, 4, 4, 5, 7, 8]<br>
[1, 1, 2, 3, 4, 4, 4, 5, 7, 8]<br>
[4, 4, 4, 4, 4, 4, 4, 4, 4, 4]<br>
<br>

위치 인코딩을 사용한 모델은 5 에폭 만에 토큰 정확도 98.7%에 도달했고, 이후 시험 데이터의 시퀀스 중 약 93~98%를 한 자리도 틀리지 않고 정렬했습니다. 시퀀스 정확도는 10개 위치 중 하나만 틀려도 0이 되므로 토큰 정확도보다 에폭마다 크게 오르내립니다.

반면 위치 인코딩을 사용하지 않은 모델은 학습이 거의 진행되지 않아, 토큰 정확도가 약 27%에 머물고 시퀀스는 하나도 맞히지 못했습니다. 마지막 줄처럼 이 모델은 모든 위치에 `4`를 출력하는데, `4`는 입력에서 세 번 등장해 **가장 많이 나온 숫자**입니다.

이는 앞에서 다룬 것처럼 어텐션이 순서를 고려하지 않기 때문입니다. 위치 정보가 없으면 모델은 **자신이 몇 번째 위치의 값을 출력해야 하는지** 알 수 없습니다. 어떤 위치든 정답은 입력에 들어 있는 숫자 중 하나이므로, 위치를 모르는 상태에서는 입력에서 가장 많이 나온 숫자를 출력해야 맞힐 확률이 가장 높습니다. 숫자 10개를 무작위로 뽑았을 때 가장 많이 나온 숫자의 개수는 평균 약 2.75개이므로, 토큰 정확도는 약 27.5% 근처에서 더 오르지 않습니다. 같은 모델 구조에서 위치 인코딩 한 줄의 유무로 결과가 이렇게 달라집니다.

위의 결과를 CPU에서 얻는 데는 두 모델을 합쳐 약 3분이 걸렸습니다.

<br>

### 세부 코드

{% highlight Python %}

self.embedding = nn.Embedding(vocab_size, d_model)
...
x = self.embedding(x) * math.sqrt(self.embedding.embedding_dim)

{% endhighlight %}

`nn.Embedding(num_embeddings, embedding_dim)`은 정수 번호를 벡터로 바꾸는 계층입니다. 내부에 `[num_embeddings, embedding_dim]` 형태의 가중치 표를 가지고, 입력된 번호에 해당하는 행을 꺼내 반환합니다. 입력이 `[배치 크기, 시퀀스 길이]` 형태의 정수 텐서라면 출력은 `[배치 크기, 시퀀스 길이, embedding_dim]` 형태가 됩니다. 예제에서는 숫자 0~9를 각각 64차원 벡터로 바꿉니다.

임베딩에 $$ \sqrt{d_{model}} $$을 곱하는 것은 트랜스포머 원 논문의 방식을 따른 것입니다. 원 논문은 임베딩 계층의 가중치에 $$ \sqrt{d_{model}} $$을 곱해 사용했습니다.

<br>

{% highlight Python %}

self.position = PositionalEncoding(d_model) if use_position else nn.Identity()

{% endhighlight %}

`nn.Identity()`는 입력을 그대로 반환하는 계층입니다. 위치 인코딩을 사용하지 않는 모델도 `forward` 함수를 바꾸지 않고 같은 코드로 만들기 위해 사용했으며, [과대적합 방지(Regularization)][16강]에서 정칙화 계층을 선택적으로 넣을 때와 같은 방법입니다.

<br>

{% highlight Python %}

output = model(x)
loss = criterion(output.reshape(-1, vocab_size), y.reshape(-1))

{% endhighlight %}

모델의 출력은 `[배치 크기, 시퀀스 길이, 범주 수]` 형태이고 정답은 `[배치 크기, 시퀀스 길이]` 형태입니다. `nn.CrossEntropyLoss`는 기본적으로 `[N, 범주 수]` 형태의 출력과 `[N]` 형태의 정답을 받으므로, `reshape`로 배치와 시퀀스 차원을 하나로 합쳐 **모든 위치를 독립된 분류 문제**로 계산합니다. 배치 크기가 64라면 640개의 분류 손실을 평균한 값이 됩니다.

- Tip : `reshape` 대신 `criterion(output.transpose(1, 2), y)`처럼 범주 차원을 두 번째로 옮겨도 같은 결과를 얻습니다. `nn.CrossEntropyLoss`는 `[배치 크기, 범주 수, 추가 차원]` 형태의 입력도 받기 때문입니다.

<br>

{% highlight Python %}

pred = model(x).argmax(dim=-1)
token_correct += (pred == y).sum().item()
seq_correct += (pred == y).all(dim=1).sum().item()

{% endhighlight %}

마지막 차원에서 `argmax`로 각 위치의 예측 범주를 구합니다. `(pred == y)`는 `[배치 크기, 시퀀스 길이]` 형태의 불리언 텐서로, 전체 합은 맞힌 토큰의 수입니다. `all(dim=1)`은 한 시퀀스의 모든 위치가 `True`일 때만 `True`를 반환하므로, 그 합은 완전히 맞힌 시퀀스의 수가 됩니다.

<br>
<br>

## 트랜스포머 모듈 정리

| 모듈 | 주요 매개변수 | 역할 | 입력과 출력 형태 |
|---|---|---|---|
| `F.scaled_dot_product_attention` | `query`, `key`, `value`, `attn_mask`, `is_causal` | 어텐션 출력 계산 | `[..., L, d]` → `[..., L, d]` |
| `nn.MultiheadAttention` | `embed_dim`, `num_heads`, `batch_first` | 헤드별 어텐션 후 결합, 가중치 반환 | `[N, L, E]` → `[N, L, E]` |
| `key_padding_mask` | 불리언, `True`가 무시할 위치 | 패딩 토큰 가리기 | `[N, S]` |
| `generate_square_subsequent_mask` | 크기 | 뒤쪽 토큰을 가리는 인과 마스크 생성 | `[L, L]` |
| `nn.Embedding` | `num_embeddings`, `embedding_dim` | 정수 번호를 벡터로 변환 | `[N, L]` → `[N, L, E]` |
| `nn.TransformerEncoderLayer` | `d_model`, `nhead`, `dim_feedforward`, `dropout`, `norm_first` | 인코더 블록 하나 | `[N, L, E]` → `[N, L, E]` |
| `nn.TransformerEncoder` | `encoder_layer`, `num_layers` | 인코더 블록을 복사해 여러 층 쌓기 | `[N, L, E]` → `[N, L, E]` |

<br>

표의 $$ N $$은 배치 크기, $$ L $$은 쿼리의 시퀀스 길이, $$ S $$는 키의 시퀀스 길이, $$ E $$는 벡터의 차원이며, 모두 `batch_first=True`를 기준으로 한 형태입니다. 트랜스포머의 모든 모듈은 입력과 출력의 형태가 같으므로, 계층을 쌓거나 바꾸어도 앞뒤의 코드를 고칠 필요가 없습니다.

PyTorch에는 디코더 블록인 `nn.TransformerDecoderLayer`와 인코더와 디코더를 모두 포함한 `nn.Transformer`도 있습니다. 디코더 블록은 인과 마스크를 적용한 셀프 어텐션과, 인코더의 출력을 키와 값으로 사용하는 교차 어텐션을 추가로 가지며, 번역처럼 입력과 출력의 길이가 다른 문제에 사용합니다. 이번 강좌의 정렬처럼 입력과 출력의 길이가 같고 위치가 일대일로 대응하는 문제는 인코더만으로 해결할 수 있습니다.

<br>
<br>

[16강]: https://076923.github.io/posts/Python-pytorch-16/
[17강]: https://076923.github.io/posts/Python-pytorch-17/
[NLP-5강]: https://076923.github.io/posts/NLP-5/
[NLP-6강]: https://076923.github.io/posts/NLP-6/
