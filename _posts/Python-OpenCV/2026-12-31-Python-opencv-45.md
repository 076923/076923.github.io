---
layout: post
title: "Python OpenCV 강좌 : 제 45강 - 연결 요소 레이블링"
tagline: "Python OpenCV Connected Component Labeling"
image: /assets/images/opencv.png
tags: ['OpenCV']
keywords: Python, Python OpenCV, OpenCV Connected Component Labeling, OpenCV connectedComponents, OpenCV connectedComponentsWithStats
ref: Python-OpenCV
category: Python
permalink: /posts/Python-opencv-45/
comments: true
toc: true
---

## 연결 요소 레이블링(Connected Component Labeling)

<img data-src="{{ site.images }}/assets/posts/Python/OpenCV/lecture-45/1.webp" class="lazyload" width="100%" height="100%"/>

`연결 요소 레이블링(Connected Component Labeling)`은 이진화 이미지에서 서로 이어진 픽셀들을 하나의 `연결 요소(Connected Component)`로 묶고, 각 연결 요소에 **고유한 번호(Label)**를 붙이는 알고리즘입니다.

결과는 입력 이미지와 같은 크기의 `레이블 맵(Label Map)`으로 반환되며, 레이블 맵의 각 픽셀에는 그 픽셀이 속한 연결 요소의 번호가 저장됩니다.

배경은 항상 **0번 레이블**이 되며, 객체는 1번부터 차례대로 번호가 붙습니다.

레이블링을 진행하면 **객체의 개수**를 세거나, 객체마다 **면적**, **경계 사각형**, **무게 중심**을 한 번에 구할 수 있습니다.

레이블링은 하얀색 픽셀을 객체로 판단하므로, [이진화][12강]를 통해 객체는 하얀색, 배경은 검은색이 되도록 변환한 이미지를 사용합니다.

<br>
<br>

## 메인 코드

{% highlight Python %}

import numpy as np
import cv2

src = cv2.imread("Image/coins.png")
gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
ret, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

retval, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

colors = np.random.default_rng(0).integers(0, 256, (retval, 3), dtype=np.uint8)
colors[0] = 0
colors[stats[:, cv2.CC_STAT_AREA] < 100] = 0
dst = colors[labels]

for i in range(1, retval):
    x, y, w, h, area = stats[i]
    if area < 100:
        continue

    cx, cy = centroids[i]
    cv2.rectangle(dst, (x, y), (x + w - 1, y + h - 1), (0, 0, 255), 2)
    cv2.circle(dst, (int(cx), int(cy)), 5, (255, 255, 255), -1)
    print(i, stats[i], centroids[i])

print(retval)

cv2.imshow("dst", dst)
cv2.waitKey()
cv2.destroyAllWindows()

{% endhighlight %}

<br>

### 세부 코드

{% highlight Python %}

gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
ret, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

{% endhighlight %}

연결 요소 레이블링 함수는 **8비트 단일 채널** 이미지를 입력으로 사용합니다.

입력 이미지를 그레이스케일로 변환한 다음 이진화를 진행합니다.

예제 이미지는 배경이 어둡고 동전이 밝으므로, `cv2.THRESH_BINARY`로 이진화하면 동전은 하얀색(255), 배경은 검은색(0)이 됩니다.

- Tip : 레이블링 함수는 0이 아닌 픽셀을 모두 객체로 판단합니다. 객체가 배경보다 어둡다면 `cv2.THRESH_BINARY_INV`를 사용해 반전된 이진화 이미지를 만듭니다.

<br>

{% highlight Python %}

retval, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

{% endhighlight %}

`통계 포함 연결 요소 레이블링 함수(cv2.connectedComponentsWithStats)`로 이진화 이미지에서 연결 요소를 찾고, 각 연결 요소의 통계 정보를 계산합니다.

`retval, labels, stats, centroids = cv2.connectedComponentsWithStats(image, labels, stats, centroids, connectivity, ltype)`는 `입력 이미지(image)`에서 `연결성(connectivity)`을 기준으로 연결 요소를 찾아 `레이블 개수(retval)`, `레이블 맵(labels)`, `통계(stats)`, `무게 중심(centroids)`을 반환합니다.

`연결성(connectivity)`은 픽셀이 이어져 있다고 판단하는 이웃의 범위이며, **4** 또는 **8**만 사용할 수 있습니다. 기본값은 8입니다.

`레이블 형식(ltype)`은 레이블 맵의 데이터 형식이며, `cv2.CV_32S`(기본값) 또는 `cv2.CV_16U`를 사용할 수 있습니다.

`레이블 개수(retval)`는 **배경을 포함한** 레이블의 개수입니다. 그러므로 실제 객체의 개수는 `retval - 1`입니다.

`레이블 맵(labels)`은 입력 이미지와 같은 `(Height, Width)` 크기의 `int32` 배열이며, 각 픽셀에 0부터 `retval - 1`까지의 레이블 번호가 저장됩니다.

`통계(stats)`는 `(retval, 5)` 크기의 `int32` 배열이며, 각 행은 하나의 레이블에 대한 정보를 담습니다.

`무게 중심(centroids)`은 `(retval, 2)` 크기의 `float64` 배열이며, 각 행은 레이블의 무게 중심 `(x, y)` 좌표입니다.

`통계(stats)`의 각 열은 다음 상수로 접근할 수 있습니다.

| 상수 | 값 | 의미 |
|:---:|:---:|:---:|
| cv2.CC_STAT_LEFT | 0 | 경계 사각형의 왼쪽 x 좌표 |
| cv2.CC_STAT_TOP | 1 | 경계 사각형의 위쪽 y 좌표 |
| cv2.CC_STAT_WIDTH | 2 | 경계 사각형의 너비 |
| cv2.CC_STAT_HEIGHT | 3 | 경계 사각형의 높이 |
| cv2.CC_STAT_AREA | 4 | 연결 요소의 면적(픽셀 개수) |

- Tip : 0번 레이블은 배경입니다. 예제 이미지에서 `stats[0]`은 `[0, 0, 1280, 720, 788647]`로, 경계 사각형이 이미지 전체이고 면적은 객체가 아닌 픽셀의 개수입니다.

<br>

{% highlight Python %}

colors = np.random.default_rng(0).integers(0, 256, (retval, 3), dtype=np.uint8)
colors[0] = 0
colors[stats[:, cv2.CC_STAT_AREA] < 100] = 0
dst = colors[labels]

{% endhighlight %}

레이블마다 색상을 정해 레이블 맵을 컬러 이미지로 시각화합니다.

`colors`는 `(retval, 3)` 크기의 배열로, `colors[i]`가 `i`번 레이블의 BGR 색상이 됩니다.

배경인 0번 레이블과 **면적이 100 픽셀 미만인 레이블**은 검은색으로 지정해 출력 이미지에서 제외합니다. 예제 이미지에 흩어진 작은 점들은 면적이 9~36 픽셀이므로 모두 제외됩니다.

Numpy의 인덱싱을 적용해 `colors[labels]`를 진행하면, 레이블 맵의 각 픽셀이 해당 레이블의 색상으로 바뀌어 `(Height, Width, 3)` 크기의 컬러 이미지가 됩니다.

<br>

{% highlight Python %}

for i in range(1, retval):
    x, y, w, h, area = stats[i]
    if area < 100:
        continue

    cx, cy = centroids[i]
    cv2.rectangle(dst, (x, y), (x + w - 1, y + h - 1), (0, 0, 255), 2)
    cv2.circle(dst, (int(cx), int(cy)), 5, (255, 255, 255), -1)
    print(i, stats[i], centroids[i])

{% endhighlight %}

**반복문**을 사용해 1번 레이블부터 객체마다 경계 사각형과 무게 중심을 그립니다.

`stats[i]`의 다섯 값은 차례대로 **x 좌표**, **y 좌표**, **너비**, **높이**, **면적**이므로 한 번에 나누어 받을 수 있습니다.

면적이 100 픽셀 미만인 레이블은 잡음으로 판단해 건너뜁니다.

경계 사각형의 오른쪽 아래 좌표는 `(x + w - 1, y + h - 1)`입니다. 너비가 `w`인 사각형은 `x`부터 `x + w - 1`까지의 픽셀을 차지합니다.

`무게 중심(centroids)`은 실수형이므로, 원 그리기 함수에 사용하기 위해 `int`로 형변환합니다.

<br>
<br>

## 출력 결과

<img data-src="{{ site.images }}/assets/posts/Python/OpenCV/lecture-45/3.webp" class="lazyload" width="100%" height="100%"/>

{% highlight Python %}

1 [1080   40  120  120 7200] [1139.5   99.5]
6 [  620    90   161   161 20408] [700.00514504 169.99754998]
7 [  110   110   141   141 15657] [180.01073002 180.        ]
9 [  360   140   121   121 11541] [420.00779828 200.        ]
10 [  935   155   131   131 13525] [1000.  220.]
22 [  175   405   151   151 17955] [249.99420774 480.00222779]
24 [  830   430   141   141 15659] [899.99463567 500.00536433]
26 [  500   440   201   141 20703] [599.99647394 509.9978264 ]
28 [1065  465  111  111 9722] [1120.00545155  520.00174861]
35

{% endhighlight %}

레이블 개수는 배경을 포함해 **35개**이며, 이 중 면적이 100 픽셀 이상인 객체는 **9개**입니다. 나머지 25개는 작은 점으로 이루어진 잡음입니다.

레이블 번호는 이미지를 왼쪽 위부터 한 줄씩 훑으며 객체를 처음 만나는 순서로 붙습니다. 잡음에도 번호가 붙기 때문에 출력되는 레이블 번호가 1, 6, 7, 9처럼 띄엄띄엄 나타납니다.

**26번 레이블**은 서로 겹쳐 있는 동전 두 개가 하나의 연결 요소로 묶인 결과입니다. 레이블링은 이어진 픽셀을 하나로 묶을 뿐, 맞닿은 객체를 나누지는 않습니다.

**1번 레이블**은 꼭짓점만 맞닿은 사각형 두 개가 하나로 묶인 결과입니다. 이는 연결성을 **8**로 설정했기 때문이며, 연결성에 따른 차이는 아래에서 확인합니다.

<br>
<br>

## 추가 정보

### 연결성

<img data-src="{{ site.images }}/assets/posts/Python/OpenCV/lecture-45/2.webp" class="lazyload" width="100%" height="100%"/>

`4-연결성(4-connectivity)`은 상, 하, 좌, 우 네 방향의 이웃만 이어진 것으로 판단합니다.

`8-연결성(8-connectivity)`은 상, 하, 좌, 우에 대각선 네 방향을 더한 여덟 방향의 이웃을 이어진 것으로 판단합니다.

예제 이미지의 사각형 두 개는 꼭짓점의 대각선 방향으로만 맞닿아 있습니다. 4-연결성에서는 서로 다른 레이블이 되고, 8-연결성에서는 하나의 레이블이 됩니다.

같은 이미지에서 4-연결성을 사용하면 레이블 개수가 **36개**로, 8-연결성(35개)보다 하나 많아집니다.

- Tip : 연결성에 4와 8 이외의 값을 입력하면 오류가 발생합니다.

<br>

### 연결 요소 레이블링 함수

{% highlight Python %}

retval, labels = cv2.connectedComponents(binary, connectivity=8)

{% endhighlight %}

`연결 요소 레이블링 함수(cv2.connectedComponents)`는 통계 정보 없이 `레이블 개수(retval)`와 `레이블 맵(labels)`만 반환합니다.

`retval, labels = cv2.connectedComponents(image, labels, connectivity, ltype)`의 매개변수는 `cv2.connectedComponentsWithStats`와 같습니다.

객체의 개수나 레이블 맵만 필요하다면 이 함수를 사용하고, 면적이나 경계 사각형이 필요하다면 `cv2.connectedComponentsWithStats`를 사용합니다.

<br>

### 윤곽선 검출과의 차이

[윤곽선 검출][21강] 함수(cv2.findContours)도 이진화 이미지에서 객체를 찾는다는 점은 같지만, 반환하는 정보가 다릅니다.

| 구분 | 연결 요소 레이블링 | 윤곽선 검출 |
|:---:|:---:|:---:|
| 반환 정보 | 픽셀마다 레이블 번호가 저장된 레이블 맵 | 객체 경계를 이루는 점들의 좌표 |
| 면적 · 경계 사각형 · 무게 중심 | `cv2.connectedComponentsWithStats`가 함께 반환 | `cv2.contourArea`, `cv2.boundingRect`, `cv2.moments`로 따로 계산 |
| 계층 구조 | 없음 | 외곽 · 내곽 윤곽선의 계층 구조 제공 |
| 주요 용도 | 객체 개수 세기, 픽셀 단위 마스크 생성, 작은 잡음 제거 | 객체 모양 분석, 다각형 근사, 윤곽선 그리기 |

예제 이미지에서 `cv2.RETR_EXTERNAL`로 외곽 윤곽선을 검출하면 **34개**가 검출되며, 이는 배경을 제외한 레이블 개수(35 - 1)와 같습니다.

특정 객체의 픽셀만 골라내야 한다면 `labels == i`로 바로 마스크를 만들 수 있으므로 연결 요소 레이블링이 편리합니다.

[12강]: https://076923.github.io/posts/Python-opencv-12/
[21강]: https://076923.github.io/posts/Python-opencv-21/
