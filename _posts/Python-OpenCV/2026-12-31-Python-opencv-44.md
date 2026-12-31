---
layout: post
title: "Python OpenCV 강좌 : 제 44강 - 히스토그램 평활화"
tagline: "Python OpenCV Histogram Equalization"
image: /assets/images/opencv.png
tags: ['OpenCV']
keywords: Python, Python OpenCV, OpenCV Histogram Equalization, OpenCV equalizeHist, OpenCV CLAHE, OpenCV createCLAHE
ref: Python-OpenCV
category: Python
permalink: /posts/Python-opencv-44/
comments: true
toc: true
---

## 히스토그램 평활화(Histogram Equalization)

<img data-src="{{ site.images }}/assets/posts/Python/OpenCV/lecture-44/1.webp" class="lazyload" width="100%" height="100%"/>

`히스토그램 평활화(Histogram Equalization)`란 이미지의 픽셀값 분포가 **0 ~ 255 범위 전체에 고르게 퍼지도록** 픽셀값을 다시 배치하는 방법입니다.

픽셀값이 좁은 범위에 몰려 있는 이미지는 밝은 부분과 어두운 부분의 차이가 작아 `대비(Contrast)`가 낮게 보입니다.

[히스토그램][Python OpenCV 33강]으로 확인하면 막대가 일부 구간에만 모여 있으며, 평활화를 적용하면 이 막대들이 전체 범위로 넓게 펼쳐집니다.

평활화는 `누적 분포 함수(Cumulative Distribution Function, CDF)`를 변환 함수로 사용합니다.

픽셀값 `i`의 개수를 `h(i)`라 할 때, 누적 분포 함수는 다음과 같습니다.

$$ cdf(v) = \sum_{i=0}^{v} h(i) $$

<br>

이미지의 크기가 `M × N`일 때, 평활화된 픽셀값은 누적 분포 함수를 0 ~ 255 범위로 정규화해 계산합니다.

$$ dst(x, y) = \text{round}\left( \frac{cdf(src(x, y)) - cdf_{min}}{M \times N - cdf_{min}} \times 255 \right) $$

<br>

$$ cdf_{min} $$은 누적 분포 함수에서 0이 아닌 가장 작은 값입니다. 이미지에서 가장 어두운 픽셀은 0이 되고 가장 밝은 픽셀은 255가 되며, **픽셀이 많이 몰려 있는 구간일수록 넓은 범위로 펼쳐집니다.**

위 그림은 원본 이미지와 평활화된 이미지의 히스토그램(막대)과 누적 분포 함수(선)입니다. 평활화 후에는 누적 분포 함수가 직선에 가까워집니다.

- Tip : 평활화는 픽셀값을 다른 값으로 옮길 뿐 새로운 밝기 단계를 만들지 않습니다. 그러므로 히스토그램이 완전히 평평해지지 않고, 막대 사이에 빈 구간이 생깁니다.

<br>
<br>

## 메인 코드

{% highlight Python %}

import cv2
import numpy as np

src = cv2.imread("Image/village.jpg")
gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

equalize = cv2.equalizeHist(gray)

clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
adaptive = clahe.apply(gray)

print(gray.min(), gray.max())
print(equalize.min(), equalize.max())
print(adaptive.min(), adaptive.max())

dst = np.hstack([gray, equalize, adaptive])

cv2.imshow("dst", dst)
cv2.waitKey(0)
cv2.destroyAllWindows()

{% endhighlight %}

**결과**
:<br>
36 123<br>
0 255<br>
30 152<br>
<br>

<br>

### 세부 코드

{% highlight Python %}

src = cv2.imread("Image/village.jpg")
gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

{% endhighlight %}

`원본 이미지(src)`를 불러온 뒤, `그레이스케일(gray)`로 변환합니다.

예제 이미지는 전체적으로 대비가 낮고, 왼쪽으로 갈수록 어두워지는 이미지입니다. 그레이스케일 이미지의 픽셀값은 **36 ~ 123** 범위에만 분포합니다.

<br>

{% highlight Python %}

equalize = cv2.equalizeHist(gray)

{% endhighlight %}

`히스토그램 평활화 함수(cv2.equalizeHist)`로 이미지 전체에 대해 평활화를 적용합니다.

`cv2.equalizeHist(src)`는 `입력 이미지(src)`의 히스토그램으로 누적 분포 함수를 계산하고, 앞의 수식으로 픽셀값을 변환합니다.

입력 이미지는 **8 비트 단일 채널** 이미지만 사용할 수 있습니다. 색상 이미지를 그대로 입력하면 오류가 발생합니다.

평활화 결과의 픽셀값은 **0 ~ 255** 범위로 넓어집니다.

이 방식은 이미지 전체의 히스토그램 하나만 사용하므로 `전역 평활화`라고 부릅니다. 전역 평활화는 이미지 전체의 대비를 높이지만, 밝기가 고르지 않은 이미지에서는 **어두운 영역은 더 어둡게, 밝은 영역은 더 밝게** 변할 수 있습니다.

또한 대비와 함께 **노이즈도 강조됩니다.**

<br>

{% highlight Python %}

clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
adaptive = clahe.apply(gray)

{% endhighlight %}

전역 평활화의 단점을 줄이기 위해 `CLAHE(Contrast Limited Adaptive Histogram Equalization)`를 사용할 수 있습니다.

CLAHE는 이미지를 여러 개의 `타일(Tile)`로 나눈 뒤, **타일마다 따로 평활화를 적용합니다.** 각 영역의 밝기에 맞춰 평활화가 진행되므로, 어두운 영역과 밝은 영역의 세부 정보를 함께 살릴 수 있습니다.

타일마다 평활화를 적용하면 픽셀값이 비슷한 영역에서 노이즈가 크게 강조되므로, 히스토그램의 각 막대가 `대비 제한 값`을 넘지 않도록 자르고 잘라낸 개수를 모든 막대에 고르게 나누어 줍니다.

마지막으로 타일 경계가 드러나지 않도록 인접한 타일의 변환 결과를 `양선형 보간`으로 연결합니다.

<br>

`CLAHE 생성 함수(cv2.createCLAHE)`로 CLAHE 객체를 생성합니다.

`cv2.createCLAHE(clipLimit, tileGridSize)`는 `대비 제한 값(clipLimit)`과 `타일 격자 크기(tileGridSize)`를 설정합니다.

`대비 제한 값(clipLimit)`은 히스토그램 막대가 가질 수 있는 최대 높이를 설정합니다. 타일 하나의 히스토그램에서 **막대의 평균 높이에 대비 제한 값을 곱한 값**이 최대 높이가 됩니다.

`타일 격자 크기(tileGridSize)`는 이미지를 나눌 타일의 `(가로 개수, 세로 개수)`입니다. `(8, 8)`은 이미지를 64개의 타일로 나눕니다.

두 매개변수를 생략하면 대비 제한 값은 **40.0**, 타일 격자 크기는 **(8, 8)**을 사용합니다.

<br>

`CLAHE 적용 메서드(clahe.apply)`로 이미지에 CLAHE를 적용합니다.

`clahe.apply(src)`는 `입력 이미지(src)`에 평활화를 적용한 결과를 반환합니다. 입력 이미지는 **8 비트 또는 16 비트 단일 채널** 이미지를 사용할 수 있습니다.

CLAHE 결과는 **30 ~ 152** 범위로, 전역 평활화보다 픽셀값의 범위가 좁지만 영역마다 밝기를 따로 조정합니다.

<br>

{% highlight Python %}

dst = np.hstack([gray, equalize, adaptive])

{% endhighlight %}

세 이미지는 크기가 같으므로 `병합 함수(np.hstack)`로 연결해 결과를 비교합니다.

<br>
<br>

## 출력 결과

<img data-src="{{ site.images }}/assets/posts/Python/OpenCV/lecture-44/2.webp" class="lazyload" width="100%" height="100%"/>

왼쪽부터 원본 이미지, 전역 평활화, CLAHE 결과입니다.

전역 평활화는 이미지 전체의 대비가 크게 높아지지만, 왼쪽의 나무는 어둠에 묻히고 오른쪽 하늘은 흰색에 가깝게 변합니다. CLAHE는 대비가 높아지는 정도는 작지만, 왼쪽과 오른쪽 영역의 세부 형태를 함께 유지합니다.

<br>
<br>

## 추가 정보

### 대비 제한 값

<img data-src="{{ site.images }}/assets/posts/Python/OpenCV/lecture-44/3.webp" class="lazyload" width="100%" height="100%"/>

왼쪽부터 대비 제한 값을 `1.0`, `4.0`, `40.0`으로 설정한 CLAHE 결과입니다.

대비 제한 값이 `1.0`이면 막대가 평균 높이에서 잘리므로, 히스토그램이 거의 평평해져 원본과 비슷한 결과가 됩니다. 값이 커질수록 대비가 강해지며, `40.0`처럼 큰 값을 사용하면 타일마다 대비가 크게 강조되고 노이즈도 함께 커집니다.

대비 제한 값은 이미지의 노이즈 정도에 따라 **2.0 ~ 4.0** 정도에서 시작해 결과를 보며 조정합니다.

<br>

### 색상 이미지 평활화

{% highlight Python %}

import cv2

src = cv2.imread("Image/village.jpg")

ycrcb = cv2.cvtColor(src, cv2.COLOR_BGR2YCrCb)
y, cr, cb = cv2.split(ycrcb)

clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
y = clahe.apply(y)

ycrcb = cv2.merge([y, cr, cb])
dst = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

cv2.imshow("dst", dst)
cv2.waitKey(0)
cv2.destroyAllWindows()

{% endhighlight %}

평활화 함수는 단일 채널 이미지만 입력할 수 있으므로, 색상 이미지는 채널을 분리해 평활화해야 합니다.

이때 **B, G, R 채널을 각각 평활화하면 채널마다 다른 변환 함수가 적용되어 색상의 비율이 바뀝니다.**

그러므로 [색상 공간 변환][Python OpenCV 10강]으로 이미지를 `YCrCb` 색상 공간으로 변환한 뒤, 밝기를 나타내는 `Y` 채널에만 평활화를 적용합니다.

색상 정보를 담은 `Cr`, `Cb` 채널은 그대로 두고 [채널 병합][Python OpenCV 17강]으로 다시 합친 뒤, BGR 색상 공간으로 변환합니다.

- Tip : `HSV` 색상 공간으로 변환한 뒤, `V` 채널에만 평활화를 적용해도 같은 목적으로 사용할 수 있습니다.

<br>

<img data-src="{{ site.images }}/assets/posts/Python/OpenCV/lecture-44/4.webp" class="lazyload" width="100%" height="100%"/>

왼쪽부터 원본 이미지, Y 채널에만 CLAHE를 적용한 결과, B, G, R 채널을 각각 전역 평활화한 결과입니다.

Y 채널에만 적용한 결과는 원래의 색감을 유지하며 밝기와 대비만 바뀝니다. 채널을 각각 평활화한 결과는 세 채널의 평균 밝기가 모두 약 130으로 같아지면서, 왼쪽 하늘이 푸른색으로 변하는 등 원본에 없던 색이 나타납니다.

[Python OpenCV 10강]: https://076923.github.io/posts/Python-opencv-10/
[Python OpenCV 17강]: https://076923.github.io/posts/Python-opencv-17/
[Python OpenCV 33강]: https://076923.github.io/posts/Python-opencv-33/
