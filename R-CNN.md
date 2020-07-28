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
