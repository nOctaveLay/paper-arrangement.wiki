# Rich feature hierarchies for accurate object detection and semantic segmentation 

Tech report (v5)
Ross Girshick Jeff Donahue Trevor Darrell Jitendra Malik
UC Berkeley

link : https://arxiv.org/abs/1311.2524
code : http://www.cs.berkeley.edu/˜rbg/rcnn.

## Abstract
2개의 key insights

1. high-capacity convolutional neural networks (CNNS)을 bottom-up region proposal에 적용
   * object들을 localize하고 segment하기 위함

2. label이 붙여진 training data가 부족할 때, 보조적인 task를 위해 지도 선 학습 (정답을 알려주며 학습하는 것을 우선 하는 것)은 후에 domain-specific fine tuning을 할 때 중요한 performance boost를 산출

CNN과 region proposal을 결합하는 것을 R-CNN이라고 부르기로 함 -> Regions with CNN features.

R-CNN과 OverFeat에 대한 비교

## Introduction
### visual recognition task 
과거에는 SIFT와 HOG를 이용한 방법을 많이 했음

하지만 PASCAL VOC 물체 검출을 살펴봤을 때, 2010-2012년 동안 발전은 더뎠다.
(앙상블 시스템을 구축하는 것과 성공적인 방법에 대한 작은 변화를 채택하는 것으로 얻어진 작은 이득들만 있었다.)

SIFT와 HOG는 블록 방향 히스토그램이다.

블록 방향 히스토그램 : 대략적으로 V1에 있는 복잡한 세포들과 결합시킬 수 있는 표현이다.
V1 :  영장류의 시각 경로에서 첫번째 대뇌 피질 부위.

### 인지는 downstream에 있는 여러 단계로 일어난다.

이는 더 정보가 많은 feature를 계산하기 위해 계층적이고, 다중 스테이지 프로세스가 있을 것이라는 생각에 이르렀다.

### Fukushima의 neocognitron [19]

패턴 인식에서, 생물학적으로 영감을 받은 계층적이고 이동에 불변한 모델이다.
계층적이고 많은 스테이지가 있을 것이다라는 가정에서 시작한 과정의 앞선 시도였다.
하지만 이는 supervised training algorithm(지도 학습 알고리즘)이 부족했다.

이런 알고리즘이 Rumelhart et al.[33]에 의해 개발된 후, LeCun et al.[26]은 back-propagation 쪽으로 통하는 stochastic gradient descent가 CNN(convolutional neural network)를 학습하는데 효과적이라는 것을 알았다.

### CNN
neocognitron을 확장하는 모델의 class
CNN은 1990년대에 많이 사용되었으나, support vector machine의 부상으로 인해 주류에서 밀려나고 말았다.
2012년, Krizhevsky et al [25]는 대체로 더 좋은 이미지 분류의 정확도를 보여줌으로서 CNN에 대한 관심을 다시 일으켰다.

### ImageNet
주요 이슈 : ImageNet을 사용한 CNN 분류 결과가 어느 정도까지 object detection result를 일반화 할수 있을까?
이미지 분류와 물체 탐지에 대한 gap에 다리를 둠으로서 이를 해결했다.

### 방향성
처음에, 이 논문은 CNN이 어떻게 PASCAL VOC라는 주제에 대해 object detection을 하는 과제에서 더 높은 성능을 낼 수 있는지에 대해 HOG와 더 유사한 특징을 기반으로 한 system과 비교하여 다룰 것이다.
이를 설명하고, deep learning으로 localizing object하는 방법과 high-capacity model을 오직 작은 양의 annotation detection 데이터를 가지고 트레이닝 하는 것을 설명할 것이다.

### localizing
이미지 분류와 다르게, 이미지 탐색은 물체를 localizing하는 것이 필요하다.

#### 첫 번째 접근 : localization을 regression problem으로 프레임을 씌워보자.
하지만, Szegedy에서의 연구는 이러한 전략이 현실에서는 잘 되지 않았다고 말했다.
대안책으로 sliding-window detector를 개발했다.
CNN은 특히 적어도 20년동안 이러한 방식으로 사용되었다. 
