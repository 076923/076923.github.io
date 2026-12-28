---
layout: post
title: "Python Pytorch 강좌 : 제 17강 - 순환 신경망(Recurrent Neural Network)"
tagline: "Python PyTorch Recurrent Neural Network"
image: /assets/images/pytorch.webp
tags: ['PyTorch']
keywords: Python, Python Pytorch, Pytorch RNN, Pytorch Recurrent Neural Network, Pytorch LSTM, Pytorch GRU, Pytorch Bidirectional RNN, Pytorch pack_padded_sequence, Pytorch pad_sequence, Pytorch Gradient Clipping, clip_grad_norm_, Time Series Prediction
ref: Python-PyTorch
category: Python
permalink: /posts/Python-pytorch-17/
comments: true
toc: true
---

## 순환 신경망(Recurrent Neural Network)

[합성곱 신경망(Convolutional Neural Network)][15강]은 이미지처럼 가로와 세로로 배치된 데이터에서 지역 패턴을 찾았습니다. 그러나 문장, 음성, 주가처럼 **순서가 있는 데이터**는 앞의 값이 뒤의 값에 영향을 주며, 데이터마다 길이가 다를 수 있습니다. 이런 데이터는 고정된 크기의 입력을 받는 다층 퍼셉트론이나 합성곱 신경망으로 다루기 어렵습니다.

`순환 신경망(Recurrent Neural Network, RNN)`은 시퀀스의 원소를 하나씩 읽으면서, 지금까지 읽은 내용을 `은닉 상태(Hidden State)`라는 벡터에 담아 다음 시점으로 넘기는 신경망입니다. 모든 시점에서 같은 가중치를 사용하므로 시퀀스의 길이와 무관하게 매개변수의 수가 정해집니다. 순환 신경망의 수식과 기울기 소실 문제, LSTM과 GRU의 구조는 [순환 신경망 이론][NLP-4강]에서 자세히 다루었으며, 이번 강좌에서는 PyTorch로 직접 구현하는 방법을 다룹니다.

이번 강좌에서는 두 개의 사인파를 더한 신호를 만들고, 앞의 40개 값을 보고 **다음 값을 예측하는** 모델을 `RNN`, `LSTM`, `GRU`로 각각 학습해 비교합니다.

<br>
<br>

## 순환 계층의 입력과 출력

{% highlight Python %}

import torch
from torch import nn

torch.manual_seed(42)

rnn = nn.RNN(input_size=3, hidden_size=5, batch_first=True)
x = torch.randn(4, 7, 3)

output, h_n = rnn(x)
print(output.shape)
print(h_n.shape)
print(torch.equal(output[:, -1, :], h_n[0]))

{% endhighlight %}

**결과**
:    
torch.Size([4, 7, 5])<br>
torch.Size([1, 4, 5])<br>
True<br>
<br>

`nn.RNN(input_size, hidden_size, num_layers=1, batch_first=False, bidirectional=False)`은 기본 순환 계층입니다. `input_size`는 각 시점에 들어오는 벡터의 크기, `hidden_size`는 은닉 상태의 크기입니다.

`batch_first=True`로 지정하면 입력을 `[배치 크기, 시퀀스 길이, 입력 크기]` 순서로 받습니다. 기본값인 `False`에서는 `[시퀀스 길이, 배치 크기, 입력 크기]` 순서를 사용하므로, 데이터 로더에서 꺼낸 텐서를 그대로 넣으려면 `batch_first=True`를 지정하는 것이 편리합니다. 예제의 입력은 길이 7의 시퀀스 4개이며, 각 시점의 값은 3차원 벡터입니다.

순환 계층은 두 값을 반환합니다. 첫 번째 값인 `output`은 **모든 시점의 은닉 상태**로, `[배치 크기, 시퀀스 길이, 은닉 크기]` 형태입니다. 두 번째 값인 `h_n`은 **마지막 시점의 은닉 상태**로, `[층의 수 × 방향의 수, 배치 크기, 은닉 크기]` 형태입니다. `h_n`은 `batch_first=True`를 지정해도 배치 차원이 두 번째에 오므로 주의해야 합니다.

결과의 마지막 줄처럼, 한 방향의 단층 순환 계층에서는 `output`의 마지막 시점과 `h_n`이 같은 값입니다. 문장 분류처럼 시퀀스 전체를 하나의 벡터로 요약해야 하는 문제에서는 마지막 은닉 상태를, 품사 태깅처럼 시점마다 결과가 필요한 문제에서는 `output` 전체를 사용합니다.

- Tip : 순환 계층에 초기 은닉 상태를 직접 넣으려면 `rnn(x, h_0)`처럼 두 번째 인자로 전달합니다. 생략하면 0으로 채운 은닉 상태에서 시작합니다.

<br>

### 매개변수 수 비교

{% highlight Python %}

from torch import nn

for name, cls in [("RNN", nn.RNN), ("LSTM", nn.LSTM), ("GRU", nn.GRU)]:
    layer = cls(input_size=3, hidden_size=5, batch_first=True)
    shapes = [tuple(p.shape) for p in layer.parameters()]
    total = sum(p.numel() for p in layer.parameters())
    print(name, shapes, total)

{% endhighlight %}

**결과**
:    
RNN [(5, 3), (5, 5), (5,), (5,)] 50<br>
LSTM [(20, 3), (20, 5), (20,), (20,)] 200<br>
GRU [(15, 3), (15, 5), (15,), (15,)] 150<br>
<br>

순환 계층의 매개변수는 입력에 곱하는 가중치 `weight_ih`, 이전 은닉 상태에 곱하는 가중치 `weight_hh`, 그리고 각각의 편향 `bias_ih`, `bias_hh`의 네 개로 이루어집니다. `RNN`은 $$ 5 \times 3 + 5 \times 5 + 5 + 5 = 50 $$개의 매개변수를 가집니다.

`LSTM`은 입력 게이트, 망각 게이트, 셀 후보, 출력 게이트의 네 가지 값을 계산하므로 가중치의 첫 번째 차원이 $$ 4 \times 5 = 20 $$이 되고, 매개변수도 RNN의 4배인 200개입니다. `GRU`는 리셋 게이트, 업데이트 게이트, 후보 은닉 상태의 세 가지 값을 계산하므로 3배인 150개입니다. PyTorch는 여러 게이트의 가중치를 하나의 텐서로 이어 붙여 저장하고, 한 번의 행렬 곱으로 모든 게이트를 계산합니다.

<br>
<br>

## LSTM과 GRU

{% highlight Python %}

import torch
from torch import nn

torch.manual_seed(42)

x = torch.randn(4, 7, 3)

lstm = nn.LSTM(input_size=3, hidden_size=5, batch_first=True)
output, (h_n, c_n) = lstm(x)
print(output.shape, h_n.shape, c_n.shape)

gru = nn.GRU(input_size=3, hidden_size=5, batch_first=True)
output, h_n = gru(x)
print(output.shape, h_n.shape)

{% endhighlight %}

**결과**
:    
torch.Size([4, 7, 5]) torch.Size([1, 4, 5]) torch.Size([1, 4, 5])<br>
torch.Size([4, 7, 5]) torch.Size([1, 4, 5])<br>
<br>

`nn.LSTM`과 `nn.GRU`는 `nn.RNN`과 같은 매개변수를 받으며, 입력과 `output`의 형태도 같습니다.

차이는 두 번째 반환값에 있습니다. `LSTM`은 은닉 상태와 별도로 장기 기억을 담는 `셀 상태(Cell State)`를 가지므로, 마지막 시점의 은닉 상태 `h_n`과 셀 상태 `c_n`을 **튜플로 묶어** 반환합니다. 초기 상태를 직접 넣을 때도 `lstm(x, (h_0, c_0))`처럼 튜플로 전달합니다. `GRU`는 셀 상태 없이 은닉 상태만 사용하므로 `nn.RNN`과 같은 형식으로 반환합니다.

반환 형식만 다르고 사용법은 같으므로, 모델에서 `output`만 사용한다면 세 계층을 서로 바꿔 끼워 비교할 수 있습니다. 이번 강좌의 메인 코드도 이 방식을 사용합니다.

<br>
<br>

## 양방향과 다층 구조

{% highlight Python %}

import torch
from torch import nn

torch.manual_seed(42)

x = torch.randn(4, 7, 3)
lstm = nn.LSTM(input_size=3, hidden_size=5, num_layers=2, bidirectional=True, batch_first=True)
output, (h_n, c_n) = lstm(x)

print(output.shape)
print(h_n.shape, c_n.shape)

forward_last = output[:, -1, :5]
backward_first = output[:, 0, 5:]
print(torch.allclose(forward_last, h_n[-2]), torch.allclose(backward_first, h_n[-1]))

{% endhighlight %}

**결과**
:    
torch.Size([4, 7, 10])<br>
torch.Size([4, 4, 5]) torch.Size([4, 4, 5])<br>
True True<br>
<br>

`num_layers=2`는 순환 계층을 두 층으로 쌓아, 첫 번째 층의 `output`을 두 번째 층의 입력으로 사용합니다. `bidirectional=True`는 시퀀스를 앞에서 뒤로 읽는 계층과 뒤에서 앞으로 읽는 계층을 함께 사용합니다.

양방향 계층의 `output`은 두 방향의 은닉 상태를 이어 붙이므로 마지막 차원이 $$ 2 \times 5 = 10 $$이 됩니다. 앞의 5개는 정방향, 뒤의 5개는 역방향의 은닉 상태입니다. `h_n`의 첫 번째 차원은 $$ 층의 수 \times 방향의 수 = 2 \times 2 = 4 $$이며, `[1층 정방향, 1층 역방향, 2층 정방향, 2층 역방향]` 순서로 저장됩니다.

결과의 마지막 줄에서 주의할 점을 확인할 수 있습니다. 정방향의 마지막 은닉 상태 `h_n[-2]`는 `output`의 **마지막 시점**과 같지만, 역방향의 마지막 은닉 상태 `h_n[-1]`은 역방향이 시퀀스를 끝까지 읽은 시점, 즉 `output`의 **첫 번째 시점**과 같습니다. 그러므로 양방향 계층에서 `output[:, -1, :]`만 사용하면 역방향은 원소 하나만 읽은 결과를 쓰게 됩니다. 시퀀스 전체를 요약하려면 `torch.cat([h_n[-2], h_n[-1]], dim=1)`처럼 `h_n`에서 두 방향의 마지막 상태를 꺼내 사용합니다.

- Tip : 다층 순환 계층에서 층 사이에 드롭아웃을 적용하려면 `dropout` 매개변수를 지정합니다. 이 드롭아웃은 마지막 층의 출력에는 적용되지 않으므로, `num_layers=1`일 때는 효과가 없고 경고가 출력됩니다.

<br>
<br>

## 데이터 세트

{% highlight Python %}

import torch


def make_dataset(n_samples, seq_len=40):
    t = torch.arange(seq_len + 1).float()
    phase = torch.rand(n_samples, 1) * 2 * torch.pi
    wave = torch.sin(0.3 * t + phase) + 0.5 * torch.sin(0.9 * t + 2 * phase)
    wave = wave + 0.05 * torch.randn_like(wave)
    x = wave[:, :-1].unsqueeze(-1)
    y = wave[:, -1:]
    return x, y


torch.manual_seed(42)
x, y = make_dataset(1000)
print(x.shape, y.shape)
print(x[0, :5, 0])
print(y[0])

{% endhighlight %}

**결과**
:    
torch.Size([1000, 40, 1]) torch.Size([1000, 1])<br>
tensor([-1.1927, -0.7259, -0.0071,&nbsp;&nbsp;0.6866,&nbsp;&nbsp;0.8825])<br>
tensor([-0.9188])<br>
<br>

데이터는 별도의 파일 없이 코드로 생성합니다. 주기가 다른 두 사인파 $$ \sin(0.3t) $$와 $$ 0.5 \sin(0.9t) $$를 더한 신호에, 표준편차 0.05의 잡음을 더합니다. 시퀀스마다 시작 위치인 `phase`를 무작위로 정하므로, 각 시퀀스는 같은 규칙을 따르지만 서로 다른 구간을 보여 줍니다.

길이 41의 신호를 만든 다음, 앞의 40개를 입력 `x`로, 마지막 1개를 정답 `y`로 나눕니다. 각 시점의 값은 숫자 하나이므로 `unsqueeze(-1)`로 마지막 차원을 추가해 `[시퀀스 수, 40, 1]` 형태로 만듭니다. 순환 계층의 `input_size`가 1이 되는 이유입니다.

<br>
<br>

## 메인 코드

{% highlight Python %}

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


def make_dataset(n_samples, seq_len=40):
    t = torch.arange(seq_len + 1).float()
    phase = torch.rand(n_samples, 1) * 2 * torch.pi
    wave = torch.sin(0.3 * t + phase) + 0.5 * torch.sin(0.9 * t + 2 * phase)
    wave = wave + 0.05 * torch.randn_like(wave)
    x = wave[:, :-1].unsqueeze(-1)
    y = wave[:, -1:]
    return x, y


class RecurrentModel(nn.Module):
    def __init__(self, cell="LSTM", hidden_size=32):
        super().__init__()
        layer = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[cell]
        self.rnn = layer(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.rnn(x)
        x = self.fc(output[:, -1, :])
        return x


def train(cell, epochs=30):
    torch.manual_seed(42)
    model = RecurrentModel(cell).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)

    for epoch in range(epochs):
        model.train()
        for x, y in train_dataloader:
            x = x.to(device)
            y = y.to(device)

            output = model(x)
            loss = criterion(output, y)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        test_loss = criterion(model(x_test.to(device)), y_test.to(device)).item()
    return model, test_loss


torch.manual_seed(42)

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

x_train, y_train = make_dataset(2000)
x_test, y_test = make_dataset(500)
train_dataloader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)

baseline = nn.functional.mse_loss(x_test[:, -1, :], y_test).item()
print(f"Baseline : {baseline:.4f}")

for cell in ["RNN", "LSTM", "GRU"]:
    model, test_loss = train(cell)
    print(f"{cell} : {test_loss:.4f}")

model.eval()
with torch.inference_mode():
    prediction = model(x_test[:3].to(device)).squeeze(1)

print(y_test[:3].squeeze(1))
print(prediction)

{% endhighlight %}

**결과**
:    
Baseline : 0.1427<br>
RNN : 0.0064<br>
LSTM : 0.0033<br>
GRU : 0.0035<br>
tensor([ 1.2162, -1.1234,&nbsp;&nbsp;0.1513])<br>
tensor([ 1.1790, -1.1123,&nbsp;&nbsp;0.1777])<br>
<br>

결과는 PyTorch 2.14.1의 CPU 환경에서 실행한 값이며, 세 모델을 학습하는 데 1분 정도 걸립니다. GPU에서 실행하면 연산 순서의 차이로 소수점 아래 값이 조금 달라질 수 있습니다.

`Baseline`은 학습 없이 **입력의 마지막 값을 그대로 다음 값으로 예측**했을 때의 평균 제곱 오차로, 0.1427입니다. 세 모델 모두 이 값보다 훨씬 낮은 오차를 보이므로, 단순히 직전 값을 따라 하는 것이 아니라 신호의 규칙을 학습했다는 것을 알 수 있습니다.

`RNN`의 오차는 0.0064이고, `LSTM`과 `GRU`는 각각 0.0033, 0.0035로 RNN의 절반 정도입니다. 정답에는 표준편차 0.05의 잡음이 포함되어 있으며, 잡음은 예측할 수 없으므로 어떤 모델도 오차를 잡음의 분산인 $$ 0.05^2 = 0.0025 $$보다 크게 줄일 수 없습니다. LSTM과 GRU는 이 한계에 가까운 오차를 얻었습니다.

마지막 두 줄은 시험 데이터의 처음 세 시퀀스에 대한 정답과 GRU 모델의 예측입니다. 1.2162를 1.1790으로, -1.1234를 -1.1123으로 예측해 정답과 가까운 값을 출력합니다.

<br>

### 세부 코드

{% highlight Python %}

class RecurrentModel(nn.Module):
    def __init__(self, cell="LSTM", hidden_size=32):
        super().__init__()
        layer = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[cell]
        self.rnn = layer(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.rnn(x)
        x = self.fc(output[:, -1, :])
        return x

{% endhighlight %}

`cell` 인자에 따라 사용할 순환 계층의 클래스를 사전에서 꺼내 생성합니다. 세 계층은 생성 방법과 `output`의 형태가 같으므로, `forward`에서 두 번째 반환값을 `_`로 버리고 `output`만 사용하면 같은 코드로 세 모델을 모두 만들 수 있습니다.

`output[:, -1, :]`은 마지막 시점의 은닉 상태로, 40개의 값을 모두 읽은 결과를 담은 `[배치 크기, 32]` 형태의 벡터입니다. 이 벡터를 `nn.Linear(32, 1)`에 통과시켜 다음 값 하나를 예측합니다. 한 방향의 단층 계층이므로 `h_n[-1]`을 사용해도 같은 결과를 얻습니다.

<br>

{% highlight Python %}

x_train, y_train = make_dataset(2000)
x_test, y_test = make_dataset(500)
train_dataloader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)

{% endhighlight %}

학습 데이터 2,000개와 시험 데이터 500개를 생성합니다. 입력과 정답이 이미 텐서로 준비되어 있으므로, [데이터 세트(Data Set)][8강]에서 다룬 `TensorDataset`으로 묶어 데이터 로더에 전달합니다.

<br>

{% highlight Python %}

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.005)

{% endhighlight %}

다음 값을 실수로 예측하는 회귀 문제이므로 손실 함수로 `nn.MSELoss`를 사용합니다. 최적화 함수는 `Adam`을 사용하며, 모델과 데이터가 작아 학습률을 0.005로 조금 크게 지정했습니다.

<br>

{% highlight Python %}

loss.backward()
nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()

{% endhighlight %}

`nn.utils.clip_grad_norm_`은 역전파로 계산한 기울기의 크기를 제한하는 `기울기 클리핑(Gradient Clipping)`입니다. 기울기를 계산한 다음, 매개변수를 갱신하기 전에 호출해야 하므로 `loss.backward()`와 `optimizer.step()` 사이에 둡니다. 순환 신경망은 같은 가중치를 시점마다 반복해서 곱하므로 기울기가 갑자기 커지는 경우가 있으며, 클리핑은 이런 학습의 불안정을 막아 줍니다. 자세한 동작은 다음 절에서 확인합니다.

<br>
<br>

## 기울기 클리핑

{% highlight Python %}

import torch
from torch import nn

torch.manual_seed(42)

rnn = nn.RNN(input_size=1, hidden_size=32, batch_first=True)
nn.init.normal_(rnn.weight_hh_l0, std=0.3)

x = torch.randn(8, 100, 1)
output, _ = rnn(x)
loss = output[:, -1, :].pow(2).sum()
loss.backward()

total_norm = nn.utils.clip_grad_norm_(rnn.parameters(), max_norm=1.0)
clipped_norm = torch.norm(torch.stack([p.grad.norm() for p in rnn.parameters()]))

print(f"{total_norm.item():.4f}")
print(f"{clipped_norm.item():.4f}")

{% endhighlight %}

**결과**
:    
15091.4355<br>
1.0000<br>
<br>

예제에서는 `nn.init.normal_`로 은닉 상태에 곱하는 가중치 `weight_hh_l0`를 기본값보다 크게 초기화하고, 길이 100의 시퀀스로 역전파를 수행했습니다. [순환 신경망 이론][NLP-4강]에서 다룬 것처럼, 같은 가중치가 100번 반복해서 곱해지면서 기울기가 커지는 `기울기 폭주(Exploding Gradient)`가 발생합니다.

`nn.utils.clip_grad_norm_(parameters, max_norm)`은 모든 매개변수의 기울기를 하나의 벡터로 보고 그 크기(L2 노름)를 계산합니다. 크기가 `max_norm`보다 크면 모든 기울기에 같은 비율을 곱해 크기를 `max_norm`으로 줄이고, 작으면 그대로 둡니다. 반환값은 **클리핑하기 전의 크기**입니다.

결과에서 클리핑 전 기울기의 크기는 15091.4355이고, 클리핑 후에는 1.0000이 되었습니다. 기울기의 방향은 그대로 유지하고 크기만 줄이므로, 학습이 진행되는 방향은 바뀌지 않으면서 한 번에 매개변수가 크게 바뀌는 것을 막을 수 있습니다.

- Tip : 반환값으로 기울기의 크기를 기록해 두면 학습 상태를 확인하는 데 도움이 됩니다. 클리핑 전 크기가 계속 `max_norm`보다 훨씬 크다면 학습률이 너무 크거나 모델 구조에 문제가 있을 수 있습니다.

<br>
<br>

## 가변 길이 시퀀스

{% highlight Python %}

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

torch.manual_seed(42)

sequences = [torch.randn(5, 3), torch.randn(2, 3), torch.randn(3, 3)]
lengths = torch.tensor([len(s) for s in sequences])

padded = pad_sequence(sequences, batch_first=True)
print(padded.shape)
print(padded[1])

gru = nn.GRU(input_size=3, hidden_size=4, batch_first=True)

_, h_padded = gru(padded)
packed = pack_padded_sequence(padded, lengths, batch_first=True, enforce_sorted=False)
packed_output, h_packed = gru(packed)
output, output_lengths = pad_packed_sequence(packed_output, batch_first=True)

print(output.shape, output_lengths)
print(torch.allclose(h_packed[0, 1], output[1, 1]))
print(torch.allclose(h_padded[0, 1], output[1, 1]))
print(output[1, 2:])

{% endhighlight %}

**결과**
:    
torch.Size([3, 5, 3])<br>
tensor([[ 0.9580,&nbsp;&nbsp;1.3221,&nbsp;&nbsp;0.8172],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[-0.7658, -0.7506,&nbsp;&nbsp;1.3525],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[ 0.0000,&nbsp;&nbsp;0.0000,&nbsp;&nbsp;0.0000],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[ 0.0000,&nbsp;&nbsp;0.0000,&nbsp;&nbsp;0.0000],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[ 0.0000,&nbsp;&nbsp;0.0000,&nbsp;&nbsp;0.0000]])<br>
torch.Size([3, 5, 4]) tensor([5, 2, 3])<br>
True<br>
False<br>
tensor([[0., 0., 0., 0.],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0., 0., 0., 0.],<br>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[0., 0., 0., 0.]], grad_fn=&lt;SliceBackward0&gt;)<br>
<br>

메인 코드의 시퀀스는 모두 길이가 40이었지만, 문장처럼 실제 데이터는 길이가 서로 다른 경우가 많습니다. 텐서는 모든 원소의 크기가 같아야 하므로, 길이가 다른 시퀀스를 하나의 배치로 묶으려면 짧은 시퀀스의 뒤를 0으로 채우는 `패딩(Padding)`이 필요합니다.

`pad_sequence(sequences, batch_first=True)`는 시퀀스의 목록을 가장 긴 길이에 맞춰 0으로 채우고 하나의 텐서로 쌓습니다. 길이 5, 2, 3의 시퀀스가 `[3, 5, 3]` 형태가 되었으며, 길이가 2인 두 번째 시퀀스는 뒤의 세 시점이 0으로 채워졌습니다.

그러나 패딩한 텐서를 그대로 순환 계층에 넣으면, 순환 계층은 **0으로 채운 시점까지 모두 읽습니다.** 결과의 네 번째 줄이 `False`인 이유로, 두 번째 시퀀스의 마지막 은닉 상태 `h_padded[0, 1]`이 실제 마지막 원소를 읽은 시점(색인 1)의 은닉 상태와 다릅니다. 패딩을 세 번 더 읽으면서 은닉 상태가 바뀌었기 때문입니다.

`pack_padded_sequence(input, lengths, batch_first=True, enforce_sorted=False)`는 패딩한 텐서와 각 시퀀스의 실제 길이를 받아, 패딩을 제외한 값만 담은 `PackedSequence` 객체를 만듭니다. 순환 계층에 `PackedSequence`를 넣으면 시퀀스마다 **실제 길이까지만** 계산하므로, 결과의 세 번째 줄처럼 `h_packed`가 실제 마지막 원소를 읽은 시점의 은닉 상태와 같아집니다. `enforce_sorted=False`를 지정하면 시퀀스를 길이 순으로 미리 정렬하지 않아도 됩니다.

순환 계층이 반환한 `PackedSequence`는 `pad_packed_sequence`로 다시 패딩한 텐서와 길이로 되돌립니다. 마지막 결과처럼 실제 길이 이후의 시점은 0으로 채워집니다. 시퀀스를 요약할 때는 `output`의 마지막 시점이 아니라, 실제 길이를 반영한 `h_packed`를 사용해야 합니다.

- Tip : 정방향 단층 계층이라면 `output[torch.arange(3), lengths - 1]`처럼 실제 길이로 색인해 마지막 은닉 상태를 꺼낼 수도 있습니다. 그러나 양방향 계층에서는 역방향이 패딩부터 읽기 시작하므로 반드시 `pack_padded_sequence`를 사용해야 합니다.

<br>
<br>

## 순환 계층 정리

| 계층 | 두 번째 반환값 | 게이트 수 | 매개변수 수(입력 i, 은닉 h) |
|:---:|:---:|:---:|:---:|
| nn.RNN | `h_n` | 1 | $$ h(i + h) + 2h $$ |
| nn.LSTM | `(h_n, c_n)` | 4 | $$ 4 \left( h(i + h) + 2h \right) $$ |
| nn.GRU | `h_n` | 3 | $$ 3 \left( h(i + h) + 2h \right) $$ |

<br>

| 반환값 | 형태 | 의미 |
|:---:|:---:|:---|
| `output` | `[배치, 길이, 방향 수 × 은닉 크기]` | 마지막 층의 모든 시점 은닉 상태 |
| `h_n`, `c_n` | `[층 수 × 방향 수, 배치, 은닉 크기]` | 모든 층과 방향의 마지막 은닉 상태 |

<br>

세 순환 계층은 사용법이 같아 서로 바꾸어 실험하기 쉽습니다. 이번 실험처럼 RNN은 매개변수가 가장 적지만 긴 시퀀스에서 성능이 떨어지기 쉽고, LSTM과 GRU는 게이트로 정보의 흐름을 조절해 더 먼 시점의 정보를 활용합니다. GRU는 LSTM보다 매개변수가 적으면서 비슷한 성능을 보이는 경우가 많으므로, 두 계층을 함께 시도해 보고 선택하는 것이 좋습니다.

순환 계층을 사용할 때는 `batch_first`에 따른 입력 순서, 양방향 계층의 마지막 은닉 상태 위치, 패딩한 시퀀스의 실제 길이를 확인해야 합니다. 이 세 가지는 오류 없이 실행되면서도 잘못된 결과를 만들 수 있으므로, 예제처럼 형태와 값을 직접 출력해 확인하는 것이 확실합니다.

<br>
<br>

[8강]: https://076923.github.io/posts/Python-pytorch-8/
[15강]: https://076923.github.io/posts/Python-pytorch-15/
[NLP-4강]: https://076923.github.io/posts/NLP-4/
