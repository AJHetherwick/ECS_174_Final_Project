## What is DPM

The deformable parts model (DPM) is a pre-deep learning method to find objects in images. The basic idea of DPM uses a **root filter**, which is a flexible template of an object (for example, a blurry outline of a cat) and a **part filter**, which are smaller templates for segmented parts of an object (like the head, legs, ears, etc. of a cat). These templates are built using **Histogram of Oriented Gradients (HOG)**, which is a way to describe the shape of what is in an image patch using gradient directions to create a long vector that captures edges and outlines. Using both filters, the model convolves over an image to create a score for each location. A linear SVM learns the filters from example boxes of an object, and learns where parts go for each object class through training since this is not annotated. Hard negatives, whcih are bakcground patches that may look like the object, are mined repeatedly so the model learns to reject them. 

## My Implemenation

DPM was a state-of-the-art model at the time, and honestly hard to completely replicate. Due to our time constraints and the fact that I do not have a fast CPU, I decided to implement a simplified DPM. My implementation includes the **root filter component, but no part filters**. I used **HOG features, one linear SVM per class**, sliding window over an image pyramid, **hard negative (background patches that look like an object) mining so the model learns to reject them**, and per-class non-maximum suppression (NMS) to remove duplicate detections. Since this model has no deformable parts and no latent SVM, I will refer to it as a *"HOG + linear SVM (DPM root-filter) baseline"* in our paper.

## Limitations 
- Single fixed window per class: objects smaller than the window (after downscaling) are missed, and strongly varying
  poses/aspect ratios are covered poorly. Full DPM uses mixtures and parts for this.
- Images are downscaled (long side 320) and converted to grayscale for speed.
- HOG for training crops is computed on the cropped patch, while detection uses HOG of the whole image, so border
  gradients differ slightly. This is a standard small train/test mismatch.

## Results
test: mAP@[.5:.95]=0.014  mAP@.5=0.041
-  bird      AP@.5 = 0.000
-  cat       AP@.5 = 0.009
-  dog       AP@.5 = 0.004
-  horse     AP@.5 = 0.028
-  sheep     AP@.5 = 0.008
-  cow       AP@.5 = 0.031
-  elephant  AP@.5 = 0.060
-  bear      AP@.5 = 0.047
-  zebra     AP@.5 = 0.105
-  giraffe   AP@.5 = 0.120