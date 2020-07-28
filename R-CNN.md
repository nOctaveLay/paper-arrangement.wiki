# Rich feature hierarchies for accurate object detection and semantic segmentation 

Tech report (v5)
Ross Girshick Jeff Donahue Trevor Darrell Jitendra Malik
UC Berkeley

link : https://arxiv.org/abs/1311.2524
code : http://www.cs.berkeley.edu/˜rbg/rcnn.

## Abstract
- 2개의 key insights
1. high-capacity convolutional neural networks (CNNS)을 bottom-up region proposal에 적용
   * object들을 localize하고 segment하기 위함
2. label이 붙여진 training data가 부족할 때, 보조적인 task를 위해 지도 선 학습 (정답을 알려주며 학습하는 것을 우선 하는 것)은 후에 domain-specific fine tuning을 할 때 중요한 performance boost를 산출

- CNN과 region proposal을 결합하는 것을 R-CNN이라고 부르기로 함 -> Regions with CNN features.

- R-CNN과 OverFeat에 대한 비교

## Introduction
* visual recognition task : 과거에는 SIFT와 HOG를 이용한 방법을 많이 했음
* 하지만 PASCAL VOC 물체 검출을 살펴봤을 때, 2010-2012년 동안 발전은 더뎠다.
(앙상블 시스템을 구축하는 것과 성공적인 방법에 대한 작은 변화를 채택하는 것으로 얻어진 작은 이득들만 있었다.)
* SIFT와 HOG는 블록 방향 히스토그램이다.
> 블록 방향 히스토그램 : 대략적으로 V1에 있는 복잡한 세포들과 결합시킬 수 있는 표현이다.
> V1 :  영장류의 시각 경로에서 첫번째 대뇌 피질 부위.